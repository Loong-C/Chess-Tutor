"""
29 项红队审计缺陷专项回归测试套件（对应提交 595ca8b 审计报告 #01–#29）：
覆盖全部 P0（01–12）、P1（13–25）与 P2（26–29）边界反例，确保永不回归。
"""
from __future__ import annotations

import chess
import pytest

from app.director.chunker import build_symbolic_context_header
from app.director.fallback import build_fallback_commentary
from app.director.prompts import compact_fact_for_llm
from app.director.qa_service import (
    PositionQAService,
    _detect_immediate_opponent_threats,
    _validate_qa_llm_output,
    extract_candidate_move_from_question,
    extract_counterfactual_opponent_move,
)
from app.director.validator import validate_and_sanitize_chunk
from app.engine.stockfish_pool import StockfishPool, _evaluate_terminal
from app.engine.win_model import EngineLine, PositionEval, classify_move, cp_to_win_pct_white
from app.orchestrator.review_pipeline import parse_pgn_mainline
from app.schemas.commentary import BoardArrow
from app.schemas.game import GameHeaders
from app.schemas.move_fact import (
    ArrowBrush,
    CommentaryTier,
    GamePhase,
    MoveCategory,
    MoveIntentType,
    TacticalMotifType,
    VariationBranch,
)
from app.schemas.qa import PositionAskRequest
from app.symbolic.board_diff import see_move
from app.symbolic.extractor import analyze_transition
from app.symbolic.intent_tagger import tag_move_intents
from app.symbolic.pv_comparator import compare_critical_branches
from app.symbolic.tactics_detector import (
    detect_back_rank_weakness,
    detect_hanging_pieces,
    detect_move_tactics,
    detect_sacrifice_motif,
)


def _eval(
    fen: str,
    cp_w: int | None,
    pv: list[str],
    *,
    mate_w: int | None = None,
    second: tuple[int | None, int | None, list[str]] | None = None,
    is_terminal: bool = False,
    winner: str | None = None,
    termination: str | None = None,
) -> PositionEval:
    lines = [
        EngineLine(1, cp_w, mate_w, cp_to_win_pct_white(cp_w, mate_w, winner), pv)  # type: ignore[arg-type]
    ]
    if second is not None:
        c2, m2, pv2 = second
        lines.append(EngineLine(2, c2, m2, cp_to_win_pct_white(c2, m2), pv2))
    return PositionEval(
        fen=fen,
        lines=lines,
        is_terminal=is_terminal,
        terminal_winner=winner,  # type: ignore[arg-type]
        termination=termination,
    )


class TestP0CriticalAudits:
    """P0 #01–#12：确定性事实错误、非法着法或崩溃。"""

    @pytest.mark.asyncio
    async def test_01_null_move_rejected_in_sandbox_validator_and_qa(self) -> None:
        # 1) 沙盒传入 ["--"] 不能崩溃（不产生 uci="0000" 导致 SquareHighlight ValidationError）
        pool = StockfishPool(pool_size=1)
        svc = PositionQAService(pool=pool)
        svc._disable_llm = True
        resp = await svc.ask(
            PositionAskRequest(
                base_fen=chess.STARTING_FEN,
                sandbox_moves_san=["--"],
                question="试试空着",
            )
        )
        assert resp.sandbox_error_index == 0
        assert resp.sandbox_error_token == "--"
        assert resp.analyzed_move_san is None

        # 2) 复盘护栏拒绝 ["--", "Nc3"] 以及偏离官方 PV 的合法旁支
        b_before = chess.Board()
        mv = b_before.parse_san("e4")
        b_after = b_before.copy()
        b_after.push(mv)
        fact = analyze_transition(
            ply=1,
            board_before=b_before,
            move=mv,
            eval_before=_eval(b_before.fen(), 20, ["d2d4", "d7d5"]),
            eval_after=_eval(b_after.fen(), -250, ["e7e5", "g1f3"]),
        )
        raw_chunk = {
            "commentaries": [
                {
                    "ply": 1,
                    "tier": "critical",
                    "headline": "e4 出现破绽。",
                    "arrows": [{"orig": "e7", "dest": "e5", "brush": "threatRed"}],
                    "beats": [
                        {
                            "beat_index": 0,
                            "purpose": "punishment",
                            "title": "反击",
                            "text": "对手反击 e5。",
                            "anchor": "after_move",
                            "variation_moves": ["--", "Nc3"],
                            "arrows": [{"orig": "e7", "dest": "e5", "brush": "threatRed"}],
                        },
                        {
                            "beat_index": 1,
                            "purpose": "remedy",
                            "title": "改走 d4",
                            "text": "应该改走 d4。",
                            "anchor": "before_move",
                            # 合法但偏离官方 best_line ["d4", "d5"] 的旁支
                            "variation_moves": ["a3", "a6"],
                            "arrows": [{"orig": "d2", "dest": "d4", "brush": "bestGreen"}],
                        },
                    ],
                }
            ]
        }
        out = validate_and_sanitize_chunk(chunk_id=0, facts=[fact], raw_llm_output=raw_chunk)
        c = out.commentaries[0]
        assert "--" not in c.beats[0].variation_moves
        assert c.beats[0].variation_moves == ["e5", "Nf3"]
        # 合法旁支 ["a3", "a6"] 必须被官方 PV ["d4", "d5"] 替换
        assert c.beats[1].variation_moves == ["d4", "d5"]

        # 3) QA 护栏同样拒绝 ["--", "Nc3"]
        branch = VariationBranch(
            branch_id="punishment_line",
            anchor="after_move",
            anchor_fen=b_after.fen(),
            moves_uci=["e7e5", "g1f3"],
            moves_san=["e5", "Nf3"],
            end_fen=b_after.fen(),
            material_diff_mover_cp=0,
            summary="e5",
        )
        qa_out = _validate_qa_llm_output(
            raw={
                "answer": "对手可以走 e5。",
                "variation_branch_id": "punishment_line",
                "variation_moves": ["--", "Nc3"],
            },
            analyzed_fact=fact,
            verdict="blunder",
            best_move_san="d4",
            anchor_fen=b_after.fen(),
            variations=[branch],
            allowed_squares={"e2", "e4", "e7", "e5", "g1", "f3"},
            allowed_arrow_edges={("e7", "e5"): {ArrowBrush.THREAT_RED}},
            fallback_arrows=[BoardArrow(orig="e7", dest="e5", brush=ArrowBrush.THREAT_RED)],
            current_threats=[],
            allows_checkmate=False,
            allows_stalemate=False,
        )
        assert "--" not in qa_out.variation_moves
        assert qa_out.variation_moves == ["e5", "Nf3"]

    @pytest.mark.asyncio
    async def test_02_checkmate_branch_winner_never_inverted(self) -> None:
        # 7k/p4K2/8/8/4Q3/8/8/8 b - - 0 1，黑方只有 a6 / a5，走完均被白后 Qh1# 将死
        fen = "7k/p4K2/8/8/4Q3/8/8/8 b - - 0 1"
        b = chess.Board(fen)
        mv_a6 = b.parse_san("a6")
        b_after = b.copy()
        b_after.push(mv_a6)

        branches, _, _ = compare_critical_branches(
            b,
            mv_a6,
            b_after,
            pre_pv_uci=["a7a5", "e4h1"],
            post_pv_uci=["e4h1"],
            is_positive_critical=True,
        )
        cont = next(v for v in branches if v.branch_id == "continuation_line")
        best = next(v for v in branches if v.branch_id == "best_line")
        assert cont.end_winner == "white"
        assert "将死对手" not in cont.summary
        assert "将被对手将死" in cont.summary
        assert best.end_winner == "white"
        assert "稳住局面" not in best.summary
        assert "将死" in best.summary

        # 实引擎 QA 验证
        pool = StockfishPool(pool_size=1)
        await pool.start()
        try:
            svc = PositionQAService(pool=pool)
            svc._disable_llm = True
            resp = await svc.ask(
                PositionAskRequest(
                    base_fen=fen,
                    sandbox_moves_san=["a6"],
                    question="走 a6 怎么样？",
                )
            )
            assert "将死对手" not in resp.answer
            assert "将被对手将死" in resp.answer or "必败" in resp.answer
        finally:
            await pool.close()

    @pytest.mark.asyncio
    async def test_03_stalemate_and_insufficient_material_full_chain(self) -> None:
        # 1) 送逼和 Qg6??（实引擎）
        fen = "7k/5K2/8/8/4Q3/8/8/8 w - - 0 1"
        b = chess.Board(fen)
        mv = b.parse_san("Qg6")
        b_after = b.copy()
        b_after.push(mv)

        pool = StockfishPool(pool_size=1)
        await pool.start()
        try:
            ev_b = await pool.analyze_fen(fen, depth=12, multipv=2, movetime_ms=200)
            ev_a = await pool.analyze_fen(b_after.fen(), depth=12, multipv=2, movetime_ms=200)
            fact = analyze_transition(
                ply=1, board_before=b, move=mv, eval_before=ev_b, eval_after=ev_a
            )
            assert fact.category == MoveCategory.BLUNDER
            assert fact.termination_after == "stalemate"
            assert fact.winner_after == "draw"
            assert fact.legal_moves_count_after == 0
            assert fact.intents == []

            compact = compact_fact_for_llm(fact)
            assert compact["termination_after"] == "stalemate"
            assert compact["why_this_move_fails"]
            assert any("逼和" in str(x) for x in compact["why_this_move_fails"])

            fb = build_fallback_commentary(fact)
            assert "反击的机会" not in fb.headline
            assert all("反击的机会" not in bt.text for bt in fb.beats)
            assert any("逼和" in bt.text for bt in fb.beats)

            # 直接对逼和终局盘面提问 QA，严禁推荐“稳健出子”
            svc = PositionQAService(pool=pool)
            svc._disable_llm = True
            resp = await svc.ask(
                PositionAskRequest(base_fen=b_after.fen(), question="现在黑方最好怎么走？")
            )
            assert "稳健出子" not in resp.answer
            assert "逼和" in resp.answer
            assert resp.best_move_san is None
        finally:
            await pool.close()

        # 2) 升变子力不足判和 a8=N
        b_ins = chess.Board("8/P7/8/8/8/8/8/k1K5 w - - 0 1")
        mv_n = b_ins.parse_san("a8=N")
        b_ins_after = b_ins.copy()
        b_ins_after.push(mv_n)
        fact_ins = analyze_transition(
            ply=1,
            board_before=b_ins,
            move=mv_n,
            eval_before=_eval(b_ins.fen(), None, ["a7a8q"], mate_w=4),
            eval_after=_evaluate_terminal(b_ins_after),  # type: ignore[arg-type]
        )
        assert fact_ins.termination_after == "insufficient_material"
        assert fact_ins.winner_after == "draw"
        fb_ins = build_fallback_commentary(fact_ins)
        assert "反击的机会" not in fb_ins.headline
        assert any("子力不足" in bt.text for bt in fb_ins.beats)

    def test_04_discovered_mate_castling_mate_and_double_check_arrows(self) -> None:
        # 1) 闪将杀 Bd7# -> 真实将军来自 a8 车，箭头必须是 a8->h8，绝非 d7->h8
        b1 = chess.Board("R3B2k/8/6K1/8/8/8/8/8 w - - 0 1")
        mv1 = b1.parse_san("Bd7")
        b1_a = b1.copy()
        b1_a.push(mv1)
        f1 = analyze_transition(
            ply=1,
            board_before=b1,
            move=mv1,
            eval_before=_eval(b1.fen(), None, ["e8d7"], mate_w=1),
            eval_after=_evaluate_terminal(b1_a),  # type: ignore[arg-type]
        )
        edges1 = {(a.orig, a.dest) for a in f1.candidate_arrows}
        assert ("a8", "h8") in edges1
        assert ("d7", "h8") not in edges1

        # 2) 易位杀 O-O# -> 真实将军来自 f1 车，箭头必须是 f1->f8，绝非 g1->f8
        b2 = chess.Board("4rkr1/4p1p1/8/8/8/8/8/4K2R w K - 0 1")
        mv2 = b2.parse_san("O-O")
        b2_a = b2.copy()
        b2_a.push(mv2)
        f2 = analyze_transition(
            ply=1,
            board_before=b2,
            move=mv2,
            eval_before=_eval(b2.fen(), None, ["e1g1"], mate_w=1),
            eval_after=_evaluate_terminal(b2_a),  # type: ignore[arg-type]
        )
        edges2 = {(a.orig, a.dest) for a in f2.candidate_arrows}
        assert ("f1", "f8") in edges2
        assert ("g1", "f8") not in edges2

        # 3) 普通易位将军 O-O+ -> 必须包含 f1->f8 车将军箭头
        b3 = chess.Board("5k2/8/8/8/8/8/8/4K2R w K - 0 1")
        mv3 = b3.parse_san("O-O")
        b3_a = b3.copy()
        b3_a.push(mv3)
        _, arrows3 = tag_move_intents(b3, mv3, b3_a, phase=GamePhase.ENDGAME)
        assert any(a.orig == "f1" and a.dest == "f8" for a in arrows3)

        # 4) 失误步双将重染色：两根真实将军子箭头均应变为 intentBlue
        b4 = chess.Board("8/8/4k3/3pP3/2B5/8/8/K3R3 w - d6 0 2")
        mv4 = b4.parse_san("exd6")
        b4_a = b4.copy()
        b4_a.push(mv4)
        f4 = analyze_transition(
            ply=3,
            board_before=b4,
            move=mv4,
            eval_before=_eval(b4.fen(), 500, ["c4d5"]),
            eval_after=_eval(b4_a.fen(), -300, ["e6d6"]),
        )
        for a in f4.candidate_arrows:
            if (a.orig, a.dest) in {("c4", "e6"), ("e1", "e6")}:
                assert a.brush == ArrowBrush.INTENT_BLUE

    def test_05_absolute_pin_in_see_fork_pawn_drive_and_qa_threats(self) -> None:
        # 1) 横离钉线非法：e6 兵被 e1 车钉住不能回吃 d5，Bxd5 SEE = +100
        b1 = chess.Board("4k3/8/4p3/3p4/2B5/8/8/K3R3 w - - 0 1")
        assert see_move(b1, b1.parse_san("Bxd5")) == 100

        # 2) 受钉白兵走 e4 不能吃 d5 车或 f5 后 -> 绝不报击双、绝不报驱赶
        b2 = chess.Board("k3r3/8/8/3r1q2/8/4P3/8/4K3 w - - 0 1")
        mv2 = b2.parse_san("e4")
        b2_a = b2.copy()
        b2_a.push(mv2)
        tacs2, _ = detect_move_tactics(b2, mv2, b2_a)
        assert not any(t.motif == TacticalMotifType.FORK for t in tacs2)
        ints2, _ = tag_move_intents(b2, mv2, b2_a, phase=GamePhase.MIDDLEGAME)
        assert not any(i.intent == MoveIntentType.PAWN_BREAK_OR_SPACE for i in ints2)

        # 3) QA 当前威胁忽略受钉 e6 黑兵
        b3 = chess.Board("4k3/8/4p3/3N4/8/8/8/K3R3 w - - 0 1")
        assert _detect_immediate_opponent_threats(b3) == []

        # 4) 沿钉线回吃合法：e7 黑后可沿 e 线反吃 Rxe6 -> SEE = 0（兑车非白赚）
        b4 = chess.Board("4k3/4q3/4r3/8/8/8/8/K3R3 w - - 0 1")
        assert see_move(b4, b4.parse_san("Rxe6")) == 0

        # 5) 受钉棋子仍封锁敌王落点：白王不能在 d5 吃掉由受钉 e6 黑兵看守的 d5 兵；SEE 中受钉兵同样护格防敌王吃子
        b5 = chess.Board("4k3/8/4p3/3p4/4K3/8/8/4R3 w - - 0 1")
        assert chess.Move.from_uci("e4d5") not in b5.legal_moves
        b5b = chess.Board("4k3/8/4p3/3r4/2BK4/8/8/4R3 w - - 0 1")
        assert see_move(b5b, b5b.parse_san("Bxd5")) == 500
        # 若白兵被黑车钉在 e 线，黑王依然不能吃由受钉 e4 白兵看守的 d5 白象 -> SEE == 0
        b5d = chess.Board("4r3/8/3k4/8/2B1P3/8/8/4K3 w - - 0 1")
        assert see_move(b5d, chess.Move.from_uci("c4d5")) == 0

        # 6) 复杂中局 6v6 中心张力盘面 Alpha-Beta SEE 剪枝：结果精确且耗时极低
        import time

        b6 = chess.Board("3q2k1/1b1r1ppp/2p1pn2/3p4/2P1P3/1BN5/3R1PPP/3Q2K1 w - - 0 1")
        t0 = time.perf_counter()
        assert see_move(b6, chess.Move.from_uci("c4d5")) == 0
        assert (time.perf_counter() - t0) < 0.05

    def test_06_check_tempo_not_fabricated_as_interposition_defense(self) -> None:
        b = chess.Board("7k/8/8/4N3/8/8/r2Q4/4K3 w - - 0 1")
        mv = b.parse_san("Nf7+")
        b_a = b.copy()
        b_a.push(mv)
        intents, arrows = tag_move_intents(b, mv, b_a, phase=GamePhase.MIDDLEGAME)
        assert not any("挡在对手的进攻路线上" in i.fact_summary for i in intents)
        assert not any(a.orig == "f7" and a.dest == "d2" for a in arrows)

    def test_07_1_c4_never_emits_three_square_pawn_push_d2_d5(self) -> None:
        # 1) 标准开局 1.c4
        b = chess.Board()
        mv = b.parse_san("c4")
        b_a = b.copy()
        b_a.push(mv)
        intents, arrows = tag_move_intents(b, mv, b_a, phase=GamePhase.OPENING)
        assert all("d2-d5" not in i.fact_summary for i in intents)
        assert not any(a.orig == "d2" and a.dest == "d5" for a in arrows)
        assert any(a.orig == "c4" and a.dest == "d5" for a in arrows)

        # 2) 路径被己子堵住时（d3 有白马）走 c3，不生成 d2-d4
        b_blk = chess.Board("rnbqkbnr/pppppppp/8/8/8/3N4/PPPPPPPP/R1BQKBNR w KQkq - 0 1")
        mv_c3 = b_blk.parse_san("c3")
        b_blk_a = b_blk.copy()
        b_blk_a.push(mv_c3)
        _, arr_blk = tag_move_intents(b_blk, mv_c3, b_blk_a, phase=GamePhase.OPENING)
        assert not any(a.orig == "d2" and a.dest == "d4" for a in arr_blk)

        # 3) 黑方镜像：1.e4 c5 不生成 d7-d4；1.e4 c6 合法准备 d7-d5
        b_m = chess.Board()
        b_m.push_san("e4")
        mv_c5 = b_m.parse_san("c5")
        b_m_a = b_m.copy()
        b_m_a.push(mv_c5)
        ints_c5, arrs_c5 = tag_move_intents(b_m, mv_c5, b_m_a, phase=GamePhase.OPENING)
        assert all("d7-d4" not in i.fact_summary for i in ints_c5)
        assert not any(a.orig == "d7" and a.dest == "d4" for a in arrs_c5)

    def test_08_semi_open_file_respects_blocking_piece(self) -> None:
        # 有 d5 白马阻挡：不宣称正面施压 d7，不画 d1->d7
        b_blk = chess.Board("7k/3p4/8/3N4/8/8/8/R6K w - - 0 1")
        mv = b_blk.parse_san("Rd1")
        b_blk_a = b_blk.copy()
        b_blk_a.push(mv)
        ints_blk, arrs_blk = tag_move_intents(b_blk, mv, b_blk_a, phase=GamePhase.ENDGAME)
        assert all("正面施压敌方 d7" not in i.fact_summary for i in ints_blk)
        assert not any(a.orig == "d1" and a.dest == "d7" for a in arrs_blk)

        # 移走 d5 马：产生对 d7 的直接施压与 d1->d7 箭头
        b_clr = chess.Board("7k/3p4/8/8/8/8/8/R6K w - - 0 1")
        b_clr_a = b_clr.copy()
        b_clr_a.push(mv)
        ints_clr, arrs_clr = tag_move_intents(b_clr, mv, b_clr_a, phase=GamePhase.ENDGAME)
        assert any("正面施压敌方 d7" in i.fact_summary for i in ints_clr)
        assert any(a.orig == "d1" and a.dest == "d7" for a in arrs_clr)

    def test_09_promotion_recapture_see_and_pre_move_piece_identity(self) -> None:
        # 1) 后续回吃升变：Ra1 遭 ...bxa1=Q+ -> SEE = -1300（计入 +800cp 升后增值）
        b1 = chess.Board("7k/8/8/8/8/R7/1p6/7K w - - 0 1")
        assert see_move(b1, b1.parse_san("Ra1")) == -1300

        # 2) axb8=N+ 升变意图保留走前 a7 兵身份，绝不写成“马从 a7 撤至 b8”
        b2 = chess.Board("1r6/P2k4/q7/8/8/8/8/7K w - - 0 1")
        mv2 = b2.parse_san("axb8=N+")
        b2_a = b2.copy()
        b2_a.push(mv2)
        intents2, _ = tag_move_intents(b2, mv2, b2_a, phase=GamePhase.ENDGAME)
        joined = " ".join(i.fact_summary for i in intents2)
        assert "马从 a7" not in joined
        assert "a7 兵" in joined and "马" in joined

    def test_10_en_passant_discovered_check_hanging_and_double_check(self) -> None:
        # 1) exd6+ 移走 d5 黑兵揭露 b3->f7 闪将
        b1 = chess.Board("8/5k2/8/3pP3/8/1B6/8/K7 w - d6 0 2")
        mv1 = b1.parse_san("exd6+")
        b1_a = b1.copy()
        b1_a.push(mv1)
        tacs1, arrs1 = detect_move_tactics(b1, mv1, b1_a)
        assert any(t.motif == TacticalMotifType.DISCOVERED_CHECK and t.actor_square == "b3" for t in tacs1)
        assert any(a.orig == "b3" and a.dest == "f7" for a in arrs1)

        # 2) e4 暴露在合法 ...dxe3 e.p. 下 -> SEE == -100 且悬子列表识别 e4
        b2 = chess.Board("7k/8/8/8/3p4/8/4P3/K7 w - - 0 1")
        mv2 = b2.parse_san("e4")
        assert see_move(b2, mv2) == -100
        b2_a = b2.copy()
        b2_a.push(mv2)
        hang2, _ = detect_hanging_pieces(b2_a, chess.WHITE, post_pv_uci=["d4e3"], is_error_move=True)
        assert any("e4" in h.target_squares and h.actor_square == "d4" for h in hang2)

        # 3) exd6+ 双将：真实将军子是 c4 与 e1（不是 d6），且不声称 d6 挡住 d5
        b3 = chess.Board("8/8/4k3/3pP3/2B5/8/8/K3R3 w - d6 0 2")
        mv3 = b3.parse_san("exd6+")
        b3_a = b3.copy()
        b3_a.push(mv3)
        tacs3, _ = detect_move_tactics(b3, mv3, b3_a)
        dchk = next(t for t in tacs3 if t.motif == TacticalMotifType.DOUBLE_CHECK)
        assert set(dchk.actor_squares) == {"c4", "e1"}
        assert dchk.actor_square != "d6"
        ints3, _ = tag_move_intents(b3, mv3, b3_a, phase=GamePhase.ENDGAME)
        assert all("挡在对手的进攻路线" not in i.fact_summary for i in ints3)

        # 4) 横向牵制禁止吃过路兵反例：a4 黑王与 h4 白车同行，吃过路兵 ...dxe3 会暴露黑王而非法，故 e4 的 SEE == 0
        b4 = chess.Board("8/8/8/8/k2p3R/8/4P3/7K w - - 0 1")
        mv4 = b4.parse_san("e4")
        assert see_move(b4, mv4) == 0

    def test_11_hanging_piece_attacker_and_see_always_paired(self) -> None:
        # 7k/8/5p2/Q4r2/3P4/8/8/7K b - - 0 1，...Re5 后强行给入 PV 首着 Qxe5（SEE=-300）
        # 绝不能把 actor="a5" 和 dxe5 的 see_gain_cp=500 混拼！
        b = chess.Board("7k/8/5p2/Q4r2/3P4/8/8/7K b - - 0 1")
        mv = b.parse_san("Re5")
        b_a = b.copy()
        b_a.push(mv)
        assert see_move(b_a, chess.Move.from_uci("a5e5")) == -300
        assert see_move(b_a, chess.Move.from_uci("d4e5")) == 500
        hang, _ = detect_hanging_pieces(b_a, chess.BLACK, post_pv_uci=["a5e5"], is_error_move=True)
        assert hang
        # 必须选择真实获利的 d4 兵（SEE=+500），而不是将 a5 后与 +500 错误绑定
        assert hang[0].actor_square == "d4"
        assert hang[0].see_gain_cp == 500

    def test_12_validator_rejects_reversed_arrow_wrong_color_and_hallucinated_mate(self) -> None:
        b = chess.Board()
        mv = b.parse_san("e4")
        b_a = b.copy()
        b_a.push(mv)
        fact = analyze_transition(
            ply=1,
            board_before=b,
            move=mv,
            eval_before=_eval(b.fen(), 20, ["e2e4"]),
            eval_after=_eval(b_a.fen(), 20, ["e7e5"]),
        )

        # 1) 虚构坐标 h6 + 虚构将死 -> 必须直接降级兜底
        bad_mate = {
            "commentaries": [
                {
                    "ply": 1,
                    "tier": "concise",
                    "headline": "白后在 h6 将死。",
                    "arrows": [{"orig": "e4", "dest": "e2", "brush": "threatRed"}],
                }
            ]
        }
        out1 = validate_and_sanitize_chunk(chunk_id=0, facts=[fact], raw_llm_output=bad_mate)
        assert out1.commentaries[0].degraded_fallback is True
        assert "h6" not in out1.commentaries[0].headline
        assert all((a.orig, a.dest) != ("e4", "e2") for a in out1.commentaries[0].arrows)

        # 2) 文案合规但箭头反向 (e4->e2) 或正确边换错色 (e2->e4 threatRed) -> 必须全部过滤并回退候选蓝箭头
        bad_arrows = {
            "commentaries": [
                {
                    "ply": 1,
                    "tier": "concise",
                    "headline": "白兵挺进 e4 争夺中心。",
                    "arrows": [
                        {"orig": "e4", "dest": "e2", "brush": "intentBlue"},
                        {"orig": "e2", "dest": "e4", "brush": "threatRed"},
                    ],
                }
            ]
        }
        out2 = validate_and_sanitize_chunk(chunk_id=0, facts=[fact], raw_llm_output=bad_arrows)
        c2 = out2.commentaries[0]
        assert all((a.orig, a.dest) != ("e4", "e2") for a in c2.arrows)
        assert all(a.brush == ArrowBrush.INTENT_BLUE for a in c2.arrows)


class TestP1CausalAndQAAudits:
    """P1 #13–#25：盘面错位、因果误导、分类准确性与 QA 路由。"""

    def test_13_pv_settlement_looks_past_recapture_at_ply_6(self) -> None:
        # 歌剧院名局 3...Bg4，6 半回合合法 PV：dxe5 Nc6 exd6 Qxd6 Qxd6 Bxd6
        b = chess.Board()
        for san in ("e4", "e5", "Nf3", "d6", "d4"):
            b.push_san(san)
        mv = b.parse_san("Bg4")
        b_a = b.copy()
        b_a.push(mv)
        pv6 = ["d4e5", "b8c6", "e5d6", "d8d6", "d1d6", "f8d6"]
        branches, _, _ = compare_critical_branches(
            b, mv, b_a, pre_pv_uci=["e5d4"], post_pv_uci=pv6, is_positive_critical=False
        )
        punish = next(v for v in branches if v.branch_id == "punishment_line")
        # 展示限 5 步，但结算跨过第 6 手 Bxd6，净差为 -100（绝非 -1000 / 10.0 个兵！）
        assert len(punish.moves_san) == 5
        assert punish.material_diff_mover_cp == -100
        assert punish.material_diff_from_anchor_cp == -100
        assert "10.0" not in punish.summary

    def test_14_normal_castling_and_bare_king_do_not_fabricate_king_attack(self) -> None:
        # 1) 正常短易位 O-O 绝不报“被迫丧失易位权”或 mate_threat
        b1 = chess.Board("4k3/p7/8/8/8/8/7P/4K2R w K - 0 1")
        mv1 = b1.parse_san("h3")
        b1_a = b1.copy()
        b1_a.push(mv1)
        branches1, tacs1, _ = compare_critical_branches(
            b1, mv1, b1_a, pre_pv_uci=["e1g1"], post_pv_uci=["a7a6", "e1g1"], is_positive_critical=False
        )
        assert not any(t.motif == TacticalMotifType.MATE_THREAT for t in tacs1)
        assert all("失去王车易位权" not in v.summary for v in branches1)

        # 2) 对手只剩裸王：绝不报“不惜弃子强攻”“国王极度危险”
        b2 = chess.Board("7k/8/8/8/8/5p2/4Q3/K7 w - - 0 1")
        mv2 = b2.parse_san("Qxf3")
        b2_a = b2.copy()
        b2_a.push(mv2)
        branches2, _, _ = compare_critical_branches(
            b2, mv2, b2_a, pre_pv_uci=["e2e8"], post_pv_uci=["h8g7"], is_positive_critical=False
        )
        punish2 = next(v for v in branches2 if v.branch_id == "punishment_line")
        assert "不惜弃子强攻" not in punish2.summary
        assert "极度危险" not in punish2.summary

    def test_15_refutable_fork_skewer_pin_and_verified_see_contract(self) -> None:
        # 1) Nd6+ 遭 ...exd6 当场吃马解将 -> 不是有效击双
        b1 = chess.Board("2q1k3/4p3/8/5N2/8/8/8/4K3 w - - 0 1")
        mv1 = b1.parse_san("Nd6+")
        b1_a = b1.copy()
        b1_a.push(mv1)
        tacs1, _ = detect_move_tactics(b1, mv1, b1_a)
        assert not any(t.motif == TacticalMotifType.FORK for t in tacs1)

        # 2) Bc3 串击遭 ...Qxc3 直接吃掉 -> 不是有效串击
        b2 = chess.Board("7r/k7/8/4q3/8/8/3B4/6K1 w - - 0 1")
        mv2 = b2.parse_san("Bc3")
        b2_a = b2.copy()
        b2_a.push(mv2)
        tacs2, _ = detect_move_tactics(b2, mv2, b2_a)
        assert not any(t.motif == TacticalMotifType.SKEWER for t in tacs2)

        # 3) Re1 绝对牵制 e7 黑车，但黑车可沿钉线 ...Rxe1+ -> 绝不说“动弹不得”
        # 3a) e1 无保护时 Re1 白送车（...Rxe1+ 白赢车），不报有效绝对牵制
        b3 = chess.Board("4k3/4r3/8/8/8/8/8/R5K1 w - - 0 1")
        mv3 = b3.parse_san("Re1")
        b3_a = b3.copy()
        b3_a.push(mv3)
        tacs3, _ = detect_move_tactics(b3, mv3, b3_a)
        assert all("动弹不得" not in t.fact_summary for t in tacs3)
        # 3b) e1 有白车保护时，黑车仍可沿线反吃 ...Rxe1+，报告牵制但绝不说“动弹不得”
        b3b = chess.Board("4k3/4r3/8/8/8/8/8/R4RK1 w - - 0 1")
        mv3b = b3b.parse_san("Rae1")
        b3b_a = b3b.copy()
        b3b_a.push(mv3b)
        tacs3b, _ = detect_move_tactics(b3b, mv3b, b3b_a)
        pin3b = next(t for t in tacs3b if t.motif == TacticalMotifType.ABSOLUTE_PIN)
        assert "动弹不得" not in pin3b.fact_summary
        assert pin3b.is_forced is False

        # 4) 歌剧院 7. Qb3 弱兵击双：see_gain_cp 存可复核交换值 100（非启发式常数 130）
        b4 = chess.Board()
        for san in ("e4", "e5", "Nf3", "d6", "d4", "Bg4", "dxe5", "Bxf3", "Qxf3", "dxe5", "Bc4", "Nf6"):
            b4.push_san(san)
        mv4 = b4.parse_san("Qb3")
        b4_a = b4.copy()
        b4_a.push(mv4)
        tacs4, _ = detect_move_tactics(b4, mv4, b4_a)
        fork4 = next(t for t in tacs4 if t.motif == TacticalMotifType.FORK)
        assert fork4.see_gain_cp != 130
        assert fork4.see_gain_cp == 100
        assert fork4.salience_score == 130

    def test_16_no_future_empty_square_arrow_on_beat0_and_pv_best_protected(self) -> None:
        # 1) 煎肝 5...Nxd5（Critical 与 Concise）：Beat 0 绝不出现 f3->f7（当时 f3 是空格！）且保留 PV_BEST
        b = chess.Board("r1bqkb1r/ppp2ppp/2n2n2/3Pp1N1/2B5/8/PPPP1PPP/RNBQK2R b KQkq - 0 5")
        mv = chess.Move.from_uci("f6d5")
        ev_b = _eval(b.fen(), 23, ["c6a5", "c4b5"])
        ev_a_crit = _eval(b.fen(), 180, ["g5f7", "e8f7", "d1f3", "f7e6", "b1c3"])
        f_crit = analyze_transition(ply=10, board_before=b, move=mv, eval_before=ev_b, eval_after=ev_a_crit)
        fb_crit = build_fallback_commentary(f_crit)
        beat0_edges = {(a.orig, a.dest) for a in fb_crit.beats[0].arrows}
        assert ("f3", "f7") not in beat0_edges
        assert all(a.ply_offset == 0 for a in f_crit.candidate_arrows)
        assert any(a.orig == "c6" and a.dest == "a5" and a.brush == ArrowBrush.BEST_GREEN for a in f_crit.candidate_arrows)

        # Concise 轻度不精准步（2 箭头预算）：PV_BEST c6->a5 仍被保护不被挤掉
        ev_a_conc = _eval(b.fen(), 85, ["g5f7", "e8f7", "d1f3", "f7e6", "b1c3"])
        f_conc = analyze_transition(ply=10, board_before=b, move=mv, eval_before=ev_b, eval_after=ev_a_conc)
        assert any(a.orig == "c6" and a.dest == "a5" for a in f_conc.candidate_arrows)
        assert not any(a.orig == "f3" and a.dest == "f7" for a in f_conc.candidate_arrows)

        # 2) 菲利多尔 3.d4（6 箭头预算上限）：PV_BEST (Ng5) 绝不被惩罚箭头挤掉
        b_ph = chess.Board()
        for san in ("e4", "e5", "Nf3", "d6"):
            b_ph.push_san(san)
        mv_d4 = b_ph.parse_san("d4")
        ev_ph_b = _eval(b_ph.fen(), 50, ["f3g5", "h7h6"])
        ev_ph_a = _eval(b_ph.fen(), -220, ["c8g4", "f1c4", "d6d5", "c1e3", "g4f3"])
        f_ph = analyze_transition(ply=5, board_before=b_ph, move=mv_d4, eval_before=ev_ph_b, eval_after=ev_ph_a)
        assert any(a.orig == "f3" and a.dest == "g5" and a.brush == ArrowBrush.BEST_GREEN for a in f_ph.candidate_arrows)

    @pytest.mark.asyncio
    async def test_17_error_moves_always_have_why_fails_and_mate_beats_pawn_capture(self) -> None:
        # 1) QGD 16...Qd6（无单一悬子/底线杀的 blunder）：compact_fact_for_llm 必须仍有 why_this_move_fails
        b = chess.Board()
        for san in (
            "d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Be7", "e3", "O-O",
            "Nf3", "Nbd7", "Rc1", "c6", "Bd3", "dxc4", "Bxc4", "Nd5", "Bxe7", "Qxe7",
            "O-O", "Nxc3", "Rxc3", "e5", "Qc2", "exd4", "exd4", "Nb6", "Bb3", "Be6", "Re1",
        ):
            b.push_san(san)
        mv = b.parse_san("Qd6")
        fact = analyze_transition(
            ply=32,
            board_before=b,
            move=mv,
            eval_before=_eval(b.fen(), 30, ["e6b3"]),
            eval_after=_eval(b.fen(), 280, ["f3g5", "g7g6", "g5e6"]),
        )
        compact = compact_fact_for_llm(fact)
        assert compact.get("why_this_move_fails"), "why_this_move_fails must NEVER be missing on error moves!"

        # 2) 煎肝 5...Nxd5 若为 concise 不精准步，兜底文案不能单方面夸黑后闪击 g5
        b_fl = chess.Board("r1bqkb1r/ppp2ppp/2n2n2/3Pp1N1/2B5/8/PPPP1PPP/RNBQK2R b KQkq - 0 5")
        mv_fl = chess.Move.from_uci("f6d5")
        f_fl = analyze_transition(
            ply=10,
            board_before=b_fl,
            move=mv_fl,
            eval_before=_eval(b_fl.fen(), 23, ["c6a5"]),
            eval_after=_eval(b_fl.fen(), 85, ["g5f7", "e8f7"]),
        )
        if f_fl.tier == CommentaryTier.CONCISE:
            fb_fl = build_fallback_commentary(f_fl)
            assert "触发闪击" not in fb_fl.headline

        # 3) 初级杀 3...Nf6 允许 4.Qxf7#：实引擎 QA 兜底必须优先报告一步将死，而不是只讲吃 f7 兵
        b_sm = chess.Board()
        for san in ("e4", "e5", "Bc4", "Nc6", "Qh5"):
            b_sm.push_san(san)
        pool = StockfishPool(pool_size=1)
        await pool.start()
        try:
            svc = PositionQAService(pool=pool)
            svc._disable_llm = True
            resp = await svc.ask(
                PositionAskRequest(
                    base_fen=b_sm.fen(),
                    sandbox_moves_san=["Nf6"],
                    question="走 Nf6 怎么样？",
                )
            )
            assert "将死" in resp.answer or "Qxf7#" in resp.answer
        finally:
            await pool.close()

    def test_18_check_evasion_priority_and_no_phantom_prophylaxis_check(self) -> None:
        # 1) 唯一垫子 Bb1 -> CHECK_EVASION（绝不退化为“调整到更顺手位置”）
        b1 = chess.Board("7k/8/8/8/4B3/8/PP4P1/K6r w - - 0 1")
        mv1 = b1.parse_san("Bb1")
        b1_a = b1.copy()
        b1_a.push(mv1)
        ints1, _ = tag_move_intents(b1, mv1, b1_a, phase=GamePhase.ENDGAME)
        assert ints1[0].intent == MoveIntentType.CHECK_EVASION
        assert "唯一合法应将" in ints1[0].fact_summary and "垫" in ints1[0].fact_summary

        # 2) 唯一吃将军车 Rxe1 -> CHECK_EVASION（绝不写成“撤至安全的 e1”）
        b2 = chess.Board("k7/8/8/8/8/8/5PPP/3Rr1K1 w - - 0 1")
        mv2 = b2.parse_san("Rxe1")
        b2_a = b2.copy()
        b2_a.push(mv2)
        ints2, _ = tag_move_intents(b2, mv2, b2_a, phase=GamePhase.ENDGAME)
        assert ints2[0].intent == MoveIntentType.CHECK_EVASION
        assert "撤至安全" not in ints2[0].fact_summary and "吃掉" in ints2[0].fact_summary

        # 3) c3 挡住 b4 象将军 -> CHECK_EVASION，绝不误报“防 Nd4 发起将军骚扰”
        b3 = chess.Board("7k/8/8/5n2/1b6/8/2P5/4K3 w - - 0 1")
        mv3 = b3.parse_san("c3")
        b3_a = b3.copy()
        b3_a.push(mv3)
        ints3, _ = tag_move_intents(b3, mv3, b3_a, phase=GamePhase.ENDGAME)
        assert ints3[0].intent == MoveIntentType.CHECK_EVASION
        assert not any(i.intent == MoveIntentType.PROPHYLAXIS_RESTRICT for i in ints3)
        assert all("将军骚扰" not in i.fact_summary and "f5" not in i.fact_summary for i in ints3)

    @pytest.mark.asyncio
    async def test_19_great_requires_top_choice_horizon_conflict_and_mate_slowdown(self) -> None:
        # 1) 非首选着 d4 不能借用 PV1 (e4) 的稀缺度获得 GREAT
        ev_b = PositionEval(
            fen=chess.STARTING_FEN,
            lines=[
                EngineLine(1, 170, None, 65.0, ["e2e4"]),
                EngineLine(2, 10, None, 51.0, ["d2d4"]),
            ],
        )
        ev_a = PositionEval(fen="after", lines=[EngineLine(1, 160, None, 64.0, ["d7d5"])])
        cat, _, _, gap = classify_move(
            ply=11, mover="white", played_uci="d2d4", eval_before=ev_b, eval_after=ev_a, opening=None
        )
        assert cat != MoveCategory.GREAT
        assert gap == 0.0

        # 2) 地平线冲突：浅搜误把送杀步 Nf6 当 PV1，走后识别白方一步杀 -> 损失非 0，绝不推荐“改走 Nf6”
        b_sm = chess.Board()
        for san in ("e4", "e5", "Bc4", "Nc6", "Qh5"):
            b_sm.push_san(san)
        mv_nf6 = b_sm.parse_san("Nf6")
        ev_sm_b = _eval(b_sm.fen(), 0, ["g8f6"], second=(10, None, ["g7g6"]))
        ev_sm_a = _eval(b_sm.fen(), None, ["h5f7"], mate_w=1)
        f_sm = analyze_transition(
            ply=6, board_before=b_sm, move=mv_nf6, eval_before=ev_sm_b, eval_after=ev_sm_a
        )
        assert f_sm.category == MoveCategory.BLUNDER
        assert f_sm.mover_win_delta < -20.0
        assert f_sm.best_move_san != "Nf6"
        fb_sm = build_fallback_commentary(f_sm)
        assert "更稳妥的走法是 Nf6" not in fb_sm.headline

        # 3) 杀距拖慢 M4 -> M6（实引擎）：标记 slower_mate 且不标 BEST
        b_m = chess.Board("6k1/8/8/8/6K1/3Q4/8/8 w - - 0 1")
        mv_kg3 = b_m.parse_san("Kg3")
        b_m_a = b_m.copy()
        b_m_a.push(mv_kg3)
        pool = StockfishPool(pool_size=1)
        await pool.start()
        try:
            ev_mb = await pool.analyze_fen(b_m.fen(), depth=14, multipv=2, movetime_ms=250)
            ev_ma = await pool.analyze_fen(b_m_a.fen(), depth=14, multipv=2, movetime_ms=250)
            f_m = analyze_transition(
                ply=61, board_before=b_m, move=mv_kg3, eval_before=ev_mb, eval_after=ev_ma
            )
            assert f_m.mate_distance_change == "slower_mate"
            assert f_m.category == MoveCategory.GOOD
        finally:
            await pool.close()

    def test_20_equal_rook_trade_not_sacrifice_while_opera_qb8_is(self) -> None:
        # 1) 等值兑车 Rxg8 Rxg8 绝不触发弃子标记或 BRILLIANT
        b = chess.Board("r5r1/1k6/8/8/8/8/7K/R5R1 w - - 0 1")
        mv = b.parse_san("Rxg8")
        b_a = b.copy()
        b_a.push(mv)
        assert detect_sacrifice_motif(b, mv, b_a, ["a8g8"]) is False

        ev_b = _eval(b.fen(), 200, ["g1g8"], second=(-100, None, ["a1a8"]))
        ev_a = _eval(b_a.fen(), 200, ["a8g8"])
        f = analyze_transition(ply=41, board_before=b, move=mv, eval_before=ev_b, eval_after=ev_a)
        assert f.category != MoveCategory.BRILLIANT

        # 2) 歌剧院名局 16. Qb8+!! 真弃后仍能命中弃子
        b_op = chess.Board()
        for san in (
            "e4", "e5", "Nf3", "d6", "d4", "Bg4", "dxe5", "Bxf3", "Qxf3", "dxe5",
            "Bc4", "Nf6", "Qb3", "Qe7", "Nc3", "c6", "Bg5", "b5", "Nxb5", "cxb5",
            "Bxb5+", "Nbd7", "O-O-O", "Rd8", "Rxd7", "Rxd7", "Rd1", "Qe6", "Bxd7+", "Nxd7",
        ):
            b_op.push_san(san)
        mv_qb8 = b_op.parse_san("Qb8+")
        b_op_a = b_op.copy()
        b_op_a.push(mv_qb8)
        assert detect_sacrifice_motif(b_op, mv_qb8, b_op_a, ["d7b8", "d1d8"]) is True

    @pytest.mark.asyncio
    async def test_21_multi_move_sandbox_tail_evaluation_and_illegal_suffix(self) -> None:
        b = chess.Board()
        for san in ("e4", "e5", "Bc4", "Nc6", "Qh5"):
            b.push_san(san)

        pool = StockfishPool(pool_size=1)
        await pool.start()
        try:
            svc = PositionQAService(pool=pool)
            svc._disable_llm = True

            r1 = await svc.ask(
                PositionAskRequest(base_fen=b.fen(), sandbox_moves_san=["Nf6"], question="走 Nf6 怎样？")
            )
            r2 = await svc.ask(
                PositionAskRequest(base_fen=b.fen(), sandbox_moves_san=["Nf6", "Qxf7#"], question="这样呢？")
            )
            r3 = await svc.ask(
                PositionAskRequest(base_fen=b.fen(), sandbox_moves_san=["Nf6", "Qxf7#", "Ke7"], question="继续 Ke7 呢？")
            )

            assert r1.analyzed_move_san == "Nf6"
            assert not chess.Board(r1.anchor_fen).is_checkmate()
            assert r1.sandbox_error_index is None

            assert r2.analyzed_move_san == "Qxf7#"
            assert r2.evaluated_sequence_san == ["Nf6", "Qxf7#"]
            assert chess.Board(r2.anchor_fen).is_checkmate()
            assert r2.sandbox_error_index is None
            assert "将死" in r2.answer

            assert r3.analyzed_move_san == "Qxf7#"
            assert r3.evaluated_sequence_san == ["Nf6", "Qxf7#"]
            assert chess.Board(r3.anchor_fen).is_checkmate()
            assert r3.sandbox_error_index == 2
            assert r3.sandbox_error_token == "Ke7"
            assert "不合法" in r3.answer
            assert r1.answer != r2.answer != r3.answer
        finally:
            await pool.close()

    def test_22_chinese_negation_alternative_and_square_reference_routing(self) -> None:
        b_before = chess.Board()
        b_after = b_before.copy()
        b_after.push_san("e4")

        # 1) “如果不走 1.e4，改走 1.d4 呢？” -> 替代着 d2d4（而非被否定的 e2e4）
        cf1, _ = extract_counterfactual_opponent_move("如果不走 1.e4，改走 1.d4 呢？", b_before, "e4")
        assert cf1 is None
        board1, mv1 = extract_candidate_move_from_question("如果不走 1.e4，改走 1.d4 呢？", b_after, b_before)
        assert board1 is b_before
        assert mv1 == chess.Move.from_uci("d2d4")

        # 2) “1...c5 有没有问题？” -> 不触发空着反事实，在实战 1.e4 后盘面分析 c7c5
        cf2, _ = extract_counterfactual_opponent_move("1...c5 有没有问题？", b_before, "e4")
        assert cf2 is None
        board2, mv2 = extract_candidate_move_from_question("1...c5 有没有问题？", b_after, b_before)
        assert board2 is b_after
        assert mv2 == chess.Move.from_uci("c7c5")

        # 3) “e4 这个格有弱点吗？” -> 格子问题，不解析为走法 e2e4
        board3, mv3 = extract_candidate_move_from_question("e4 这个格有弱点吗？", b_after, b_before)
        assert board3 is None and mv3 is None

    @pytest.mark.asyncio
    async def test_23_counterfactual_detects_quiet_mate_in_one_threat(self) -> None:
        # 7k/r7/p7/8/8/8/2P2PPP/6K1 w - - 0 1，白走 h3，问“如果没走 h3，黑方 Re7 威胁什么？”
        b_before = chess.Board("7k/r7/p7/8/8/8/2P2PPP/6K1 w - - 0 1")
        b_after = b_before.copy()
        b_after.push_san("h3")

        pool = StockfishPool(pool_size=1)
        await pool.start()
        try:
            svc = PositionQAService(pool=pool)
            svc._disable_llm = True
            resp = await svc.ask(
                PositionAskRequest(
                    base_fen=b_after.fen(),
                    before_move_fen=b_before.fen(),
                    last_move_san="h3",
                    question="如果没走 h3，黑方 Re7 威胁什么？",
                )
            )
            assert "构不成实质威胁" not in resp.answer
            assert "Re1#" in resp.answer or "将死" in resp.answer
        finally:
            await pool.close()

    def test_24_repetition_history_preserved_for_threefold_and_fivefold(self) -> None:
        # 重复 Nf3 Nf6 Ng1 Ng8 四次 -> 完整主线保留历史栈
        pgn = "1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 5. Nf3 Nf6 6. Ng1 Ng8 7. Nf3 Nf6 8. Ng1 Ng8 *"
        _, boards, _, _, _ = parse_pgn_mainline(pgn)
        # ply 8（第 3 次出现起始局面）：非自动终局，可申请三次重复
        ev3 = _evaluate_terminal(boards[8], has_history=True)
        assert ev3 is None
        assert boards[8].can_claim_threefold_repetition() is True

        # ply 16（第 5 次出现起始局面）：自动五次重复和棋
        ev5 = _evaluate_terminal(boards[-1], has_history=True)
        assert ev5 is not None
        assert ev5.is_terminal is True
        assert ev5.termination == "fivefold_repetition"
        assert ev5.terminal_winner == "draw"
        assert ev5.repetition_count == 5

        # 对照：单独加载终点 FEN（无历史栈）返回 None
        standalone = chess.Board(boards[-1].fen())
        assert _evaluate_terminal(standalone, has_history=False) is None

    def test_25_suicidal_back_rank_queen_check_not_reported_as_mate_threat(self) -> None:
        b = chess.Board("k7/8/8/q7/8/8/5PPP/3R2K1 b - - 0 1")
        assert detect_back_rank_weakness(b, chess.WHITE, post_pv_uci=[]) is None


class TestP2EndgameSetupAndBoundaryAudits:
    """P2 #26–#29：残局意图、新牵制、SetUp FEN 与无效 FEN 边界。"""

    def test_26_passed_pawn_race_and_endgame_key_square(self) -> None:
        # 1) 通路兵赛跑 a7（后续 ...b2 a8=Q+）
        b1 = chess.Board("7k/8/P7/8/8/1p6/8/7K w - - 0 1")
        mv1 = b1.parse_san("a7")
        b1_a = b1.copy()
        b1_a.push(mv1)
        ints1, _ = tag_move_intents(b1, mv1, b1_a, phase=GamePhase.ENDGAME, post_pv_uci=["b3b2", "a7a8q"])
        assert ints1[0].intent == MoveIntentType.PASSED_PAWN_ADVANCE
        assert "中转" not in ints1[0].fact_summary
        assert "通路兵" in ints1[0].fact_summary and "带将" in ints1[0].fact_summary

        # 2) 王兵残局关键格 Kf6（e4 兵的关键格）
        b2 = chess.Board("8/3k4/8/4K3/4P3/8/8/8 w - - 0 1")
        mv2 = b2.parse_san("Kf6")
        b2_a = b2.copy()
        b2_a.push(mv2)
        ints2, _ = tag_move_intents(b2, mv2, b2_a, phase=GamePhase.ENDGAME)
        assert ints2[0].intent == MoveIntentType.ENDGAME_KING_ACTIVITY
        assert "关键格" in ints2[0].fact_summary and "f6" in ints2[0].fact_summary

    def test_27_discovered_pin_pinned_pawn_and_suppress_old_pin(self) -> None:
        # 1) Nc5 腾空 e 线形成新绝对牵制（Re1 钉 e7 马）
        b1 = chess.Board("4k3/4n3/8/8/4N3/8/8/4R1K1 w - - 0 1")
        mv1 = b1.parse_san("Nc5")
        b1_a = b1.copy()
        b1_a.push(mv1)
        tacs1, _ = detect_move_tactics(b1, mv1, b1_a)
        assert any(
            t.motif == TacticalMotifType.ABSOLUTE_PIN
            and t.actor_square == "e1"
            and "e7" in t.target_squares
            for t in tacs1
        )

        # 2) Re1 绝对牵制 e7 兵
        b2 = chess.Board("4k3/4p3/8/8/8/8/8/R5K1 w - - 0 1")
        mv2 = b2.parse_san("Re1")
        b2_a = b2.copy()
        b2_a.push(mv2)
        tacs2, _ = detect_move_tactics(b2, mv2, b2_a)
        assert any(
            t.motif == TacticalMotifType.ABSOLUTE_PIN and "e7" in t.target_squares
            for t in tacs2
        )

        # 3) 负例：旧牵制未变化时走无关步 Kh2，不重复刷屏旧牵制
        b3 = chess.Board("4k3/4n3/8/2N5/8/8/8/4R1K1 w - - 0 1")
        mv3 = b3.parse_san("Kh2")
        b3_a = b3.copy()
        b3_a.push(mv3)
        tacs3, _ = detect_move_tactics(b3, mv3, b3_a)
        assert not any(t.motif == TacticalMotifType.ABSOLUTE_PIN for t in tacs3)

    def test_28_setup_fen_preserves_fullmove_number_and_initial_context(self) -> None:
        pgn = (
            '[SetUp "1"]\n'
            '[FEN "7k/8/8/8/8/8/P7/7K b - - 0 42"]\n\n'
            "42... Kg7 43. a4 *\n"
        )
        headers, boards, moves, _, plies = parse_pgn_mainline(pgn)
        assert plies[1].move_number == 42 and plies[1].mover == "black"
        assert plies[2].move_number == 43 and plies[2].mover == "white"

        f1 = analyze_transition(
            ply=1,
            board_before=boards[0],
            move=moves[0],
            eval_before=_eval(boards[0].fen(), 100, ["h8g7"]),
            eval_after=_eval(boards[1].fen(), 100, ["a2a4"]),
        )
        assert f1.move_number == 42
        assert compact_fact_for_llm(f1)["move"] == "42...Kg7"

        ctx = build_symbolic_context_header(
            [],
            headers,
            initial_board=boards[0],
            initial_eval=_eval(boards[0].fen(), 150, ["h8g7"]),
        )
        assert ctx["opening"] != "标准起始局面"
        assert ctx["current_material_diff_white_cp"] == 100
        assert ctx["current_win_pct_white"] > 50.0

    @pytest.mark.asyncio
    async def test_29_invalid_fen_missing_king_rejected_by_engine_and_qa(self) -> None:
        bad_fen = "8/8/8/8/8/8/8/7K w - - 0 1"
        pool = StockfishPool(pool_size=1)
        with pytest.raises(ValueError):
            await pool.analyze_fen(bad_fen)

        svc = PositionQAService(pool=pool)
        svc._disable_llm = True
        with pytest.raises(ValueError):
            await svc.ask(PositionAskRequest(base_fen=bad_fen, question="怎么走？"))
