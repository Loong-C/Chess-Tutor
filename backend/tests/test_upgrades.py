"""
本次升级专项自动化测试套件：
1. 弱兵双攻/电池阵击双识别（歌剧院名局 6...Nf6 惩罚分支与 7. Qb3 对 b7/f7 的双重打击）
2. 失误步极性隔离与多步弃子惩罚扫描（双马防御 5...Nxd5 -> 6. Nxf7 Kxf7 7. Qf3+ Ke6，根治“闪击反说成缺点”）
3. 通俗表达模板检查（去除生涩自造词，保留标准棋语）
4. Ask Coach 问答服务：棋盘试下步解析、问题文本候选招法提取与护栏清洗
"""
from __future__ import annotations

import chess
import pytest

from app.director.prompts import compact_fact_for_llm
from app.director.qa_service import (
    PositionQAService,
    extract_candidate_move_from_question,
    extract_counterfactual_opponent_move,
)
from app.engine.stockfish_pool import StockfishPool
from app.engine.win_model import EngineLine, PositionEval, cp_to_win_pct_white
from app.schemas.move_fact import (
    ArrowBrush,
    GamePhase,
    MoveCategory,
    MoveIntentType,
    TacticalMotifType,
)
from app.schemas.qa import PositionAskRequest
from app.symbolic.extractor import analyze_transition
from app.symbolic.intent_tagger import tag_move_intents
from app.symbolic.tactics_detector import detect_move_tactics


def _opera_board_at_ply(target_ply: int) -> chess.Board:
    moves = ["e4", "e5", "Nf3", "d6", "d4", "Bg4", "dxe5", "Bxf3", "Qxf3", "dxe5", "Bc4", "Nf6"]
    b = chess.Board()
    for san in moves[:target_ply]:
        b.push_san(san)
    return b


class TestVisualSyncAndPolarity:
    def test_qb3_double_attack_on_b7_and_f7(self) -> None:
        # Opera Game after 6...Nf6 (ply 12), White plays 7. Qb3 attacking undefended b7 and battery-attacking f7
        b_before = _opera_board_at_ply(12)
        mv = b_before.parse_san("Qb3")
        b_after = b_before.copy()
        b_after.push(mv)

        facts, arrows = detect_move_tactics(b_before, mv, b_after)
        fork_facts = [f for f in facts if f.motif == TacticalMotifType.FORK]
        assert fork_facts, "7. Qb3 must detect double attack on b7 and f7!"
        targets = set(fork_facts[0].target_squares)
        assert {"b7", "f7"}.issubset(targets)
        arrow_edges = {(a.orig, a.dest) for a in arrows}
        assert ("b3", "b7") in arrow_edges
        assert ("b3", "f7") in arrow_edges

    def test_fried_liver_nxd5_multi_ply_sacrifice_and_polarity_separation(self) -> None:
        # 1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5 d5 5. exd5 (Black plays 5...Nxd5??)
        b_before = chess.Board(
            "r1bqkb1r/ppp2ppp/2n2n2/3Pp1N1/2B5/8/PPPP1PPP/RNBQK2R b KQkq - 0 5"
        )
        mv = chess.Move.from_uci("f6d5")
        b_after = b_before.copy()
        b_after.push(mv)

        # 使用真实 Stockfish 19 depth=16 输出作为确定性夹具，彻底消除短时限波动
        ev_before = PositionEval(
            fen=b_before.fen(),
            lines=[
                EngineLine(1, 23, None, cp_to_win_pct_white(23, None), ["c6a5", "c4b5", "c8d7", "d1e2", "f8e7"]),
                EngineLine(2, 48, None, cp_to_win_pct_white(48, None), ["b7b5", "c4f1"]),
            ],
        )
        ev_after = PositionEval(
            fen=b_after.fen(),
            lines=[
                EngineLine(1, 144, None, cp_to_win_pct_white(144, None), ["g5f7", "e8f7", "d1f3", "f7e6", "b1c3"]),
                EngineLine(2, 77, None, cp_to_win_pct_white(77, None), ["d2d4", "c6d4"]),
            ],
        )

        fact = analyze_transition(
            ply=10,
            board_before=b_before,
            move=mv,
            eval_before=ev_before,
            eval_after=ev_after,
        )

        # 1) 确认归类为错误步（mistake/blunder/inaccuracy）
        assert fact.category in (MoveCategory.MISTAKE, MoveCategory.BLUNDER, MoveCategory.INACCURACY)

        # 2) 惩罚主变摘要绝对不能再自相矛盾地说“黑方净赚子力优势”！
        punish = next((v for v in fact.variations if v.branch_id == "punishment_line"), None)
        assert punish is not None
        assert "黑方在后续净赚" not in punish.summary
        assert "黑方将在后续净赚" not in punish.summary

        # 3) d8->g5 闪击箭头绝不能涂成 threatRed
        for arr in fact.candidate_arrows:
            if arr.orig == "d8" and arr.dest == "g5":
                assert arr.brush == ArrowBrush.INTENT_BLUE

        # 4) compact_fact_for_llm 必须把 d8->g5 归入 what_mover_hoped_for，而把 Nxf7/Qf3+/王暴露归入 why_this_move_fails
        compact = compact_fact_for_llm(fact)
        hoped = compact.get("what_mover_hoped_for", [])
        fails = compact.get("why_this_move_fails", [])
        assert any("g5" in str(item) for item in hoped), "d8->g5 must be classified under what_mover_hoped_for"
        assert not any("g5" in str(item.get("targets", [])) for item in fails), "d8->g5 must NEVER enter why_this_move_fails"
        assert len(fails) >= 1, "Multi-ply punishment scanning must populate why_this_move_fails (Qf3+ fork / king exposure)"

    def test_italian_4_c3_prepares_d4_instead_of_fake_bb4_prophylaxis(self) -> None:
        # 1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 -> 核心意图是支撑 d4 中心兵推进，而非“防无威胁的 Bb4”
        b_before = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"):
            b_before.push_san(san)
        mv = b_before.parse_san("c3")
        b_after = b_before.copy()
        b_after.push(mv)

        intents, arrows = tag_move_intents(b_before, mv, b_after, phase=GamePhase.OPENING)
        all_summaries = " ".join(i.fact_summary for i in intents)
        assert "b4" not in all_summaries, f"4. c3 should NOT claim to restrict pointless Bb4! Got: {all_summaries}"
        assert intents[0].intent == MoveIntentType.CENTER_CONTROL
        assert "d4" in intents[0].fact_summary
        assert any(a.orig == "c3" and a.dest == "d4" for a in arrows)

    def test_plain_language_templates_avoid_obscure_jargon(self) -> None:
        # 检查核心符号短句不包含生涩自造词
        b_before = chess.Board("r1bqk2r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4")
        mv = chess.Move.from_uci("c1g5")
        b_after = b_before.copy()
        b_after.push(mv)
        facts, _ = detect_move_tactics(b_before, mv, b_after)
        joined = " ".join(f.fact_summary for f in facts)
        for banned in ("无根", "屏幕相对牵制", "先手双压", "垫子阻断", "阵型弹性"):
            assert banned not in joined


class TestAskCoachQAService:
    def test_extract_candidate_move_from_base_and_before_board(self) -> None:
        # Opera Game before 6...Nf6 (ply 11) vs after 6...Nf6 (ply 12)
        b_before = _opera_board_at_ply(11)
        b_after = _opera_board_at_ply(12)

        # 用户停在走完 6...Nf6 后的盘面问：“如果刚才改走 Qf6 为什么更好？” -> 自动回溯匹配 b_before
        matched_board, mv = extract_candidate_move_from_question(
            "如果刚才改走 Qf6 会怎样？", b_after, b_before
        )
        assert matched_board is b_before
        assert mv is not None and b_before.san(mv) == "Qf6"

        # 用户直接问当前轮到白方走的 Qb3 -> 直接匹配 b_after
        matched_board2, mv2 = extract_candidate_move_from_question(
            "这里走 Qb3 厉害在哪里？", b_after, b_before
        )
        assert matched_board2 is b_after
        assert mv2 is not None and b_after.san(mv2) == "Qb3"

    def test_counterfactual_without_c3_extracts_bb4_on_pre_c3_board(self) -> None:
        b_before = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"):
            b_before.push_san(san)
        b_after = b_before.copy()
        b_after.push_san("c3")

        # 1) 否定 c3 并问对手 Bb4 -> 必须进入反事实空着盘面（盘面上没有 c3 兵！）
        cf_board, cf_mv = extract_counterfactual_opponent_move(
            "如果这一步白方没有c3，黑象Bb4会造成什么威胁吗？",
            b_before,
            "c3",
        )
        assert cf_board is not None and cf_mv is not None
        assert cf_board.piece_at(chess.C3) is None, "c3 pawn must NOT exist on counterfactual board!"
        assert cf_board.piece_at(chess.C2) == chess.Piece(chess.PAWN, chess.WHITE)
        assert cf_board.san(cf_mv) == "Bb4"

        # 2) 否定 c3 但给出己方替代着法 Nc3 -> 属于回溯替代步，不进入反事实空着分支
        cf_board2, cf_mv2 = extract_counterfactual_opponent_move(
            "如果这一步白方不走c3，改走Nc3会怎样？",
            b_before,
            "c3",
        )
        assert cf_board2 is None and cf_mv2 is None

    @pytest.mark.asyncio
    async def test_qa_counterfactual_without_c3_does_not_claim_cxb4(self) -> None:
        b_before = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"):
            b_before.push_san(san)
        b_after = b_before.copy()
        b_after.push_san("c3")

        pool = StockfishPool(pool_size=1)
        await pool.start()
        try:
            svc = PositionQAService(pool=pool)
            svc._client = None
            resp = await svc.ask(
                PositionAskRequest(
                    base_fen=b_after.fen(),
                    before_move_fen=b_before.fen(),
                    last_move_san="c3",
                    question="如果这一步白方没有c3，黑象Bb4会造成什么威胁吗？我看不出来呀？",
                )
            )
            # anchor_fen 必须是无 c3 的假设盘面，绝不把 Bb4 算成送子给 c3 吃
            assert chess.Board(resp.anchor_fen).piece_at(chess.C3) is None
            assert resp.verdict is None
            assert "构不成实质威胁" in resp.answer
            assert "送子" not in resp.answer
        finally:
            await pool.close()

    @pytest.mark.asyncio
    async def test_qa_service_sandbox_fallback_is_100pct_legal(self) -> None:
        # 强制不走网络 LLM（client=None），纯测 Stockfish + 确定性问答兜底闭环
        b_before = chess.Board(
            "r1bqkb1r/ppp2ppp/2n2n2/3Pp1N1/2B5/8/PPPP1PPP/RNBQK2R b KQkq - 0 5"
        )
        pool = StockfishPool(pool_size=1)
        await pool.start()
        try:
            svc = PositionQAService(pool=pool)
            svc._client = None  # 隔离测试确定性引擎与护栏路径
            resp = await svc.ask(
                PositionAskRequest(
                    base_fen=b_before.fen(),
                    sandbox_moves_san=["Nxd5"],
                    question="为什么这里不能吃 d5 兵？",
                )
            )
            assert resp.analyzed_move_san == "Nxd5"
            assert resp.verdict in ("mistake", "blunder", "inaccuracy")
            assert resp.win_delta is not None and resp.win_delta < -5.0
            assert resp.best_move_san == "Na5"
            assert resp.variation_moves and resp.variation_anchor_fen
            # 校验返回支线 100% 合法
            vb = chess.Board(resp.variation_anchor_fen)
            for san in resp.variation_moves:
                vb.push_san(san)
        finally:
            await pool.close()
