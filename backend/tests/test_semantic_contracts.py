"""Cross-layer invariants for legal chess facts, counterfactuals and rendering frames."""
import json
from types import SimpleNamespace

import chess
import pytest

from app.director.prompts import compact_fact_for_llm
from app.director.qa_service import PositionQAService, extract_counterfactual_opponent_move
from app.director.validator import _sanitize_single_commentary, detect_prose_hallucination
from app.engine.stockfish_pool import StockfishPool, _detect_claimable_draw
from app.engine.win_model import EngineLine, PositionEval
from app.orchestrator.review_pipeline import parse_pgn_mainline
from app.schemas.qa import PositionAskRequest
from app.symbolic.board_diff import see_move
from app.symbolic.extractor import analyze_transition
from app.symbolic.pv_comparator import compare_critical_branches
from app.symbolic.tactics_detector import detect_back_rank_weakness, detect_sacrifice_motif


def position(fen, san):
    board = chess.Board(fen)
    assert board.is_valid()
    move = board.parse_san(san)
    after = board.copy()
    after.push(move)
    return board, move, after


def evaluate(board, win, pv, mate=None):
    return PositionEval(board.fen(), [EngineLine(1, None, mate, win, pv)],
                        legal_moves_count=board.legal_moves.count())


def fact_for(fen, san, *, best=None, pv=(), wins=(50, 50), mates=(None, None)):
    board, move, after = position(fen, san)
    replay = after.copy()
    post = [replay.push_san(token).uci() for token in pv]
    return analyze_transition(
        ply=board.ply() + 1, board_before=board, move=move,
        eval_before=evaluate(board, wins[0], [board.parse_san(best or san).uci()], mates[0]),
        eval_after=evaluate(after, wins[1], post, mates[1]),
    )


def arrow_edges(fact):
    return {(a.orig, a.dest) for a in fact.candidate_arrows}


def summaries(items):
    return " ".join(item.fact_summary for item in items)


def test_automatic_draw_stops_formal_replay():
    fen = "7k/7p/8/8/8/8/P7/R5K1 w - - 149 80"
    with pytest.raises(ValueError, match="终局"):
        parse_pgn_mainline(f'[SetUp "1"]\n[FEN "{fen}"]\n\n80. Rb1 h5 *')
    _, _, after = position(fen, "Rb1")
    with pytest.raises(ValueError, match="结束"):
        fact_for(after.fen(), "h5")


def test_draw_and_mate_are_distinct_in_payload_and_headline():
    f = fact_for("7k/5K2/8/8/4Q3/8/8/8 w - - 0 1", "Qg6", best="Qh1", wins=(99, 50), mates=(3, None))
    compact = compact_fact_for_llm(f)
    assert (compact["termination_after"], compact["winner_after"]) == ("stalemate", "draw")
    assert "tactic_mate_threat" not in f.skill_tags
    assert all(t.get("motif") != "mate_threat" for t in compact["why_this_move_fails"])
    out = _sanitize_single_commentary({"headline": "Qg6 已经将死黑王。"}, f)
    assert "已经将死黑王" not in out.headline
    assert "黑方获胜" not in _sanitize_single_commentary({"headline":"黑方获胜"}, f).headline


def test_see_recapture_must_evade_discovered_check():
    b, m, a = position("4k3/8/6p1/5p2/4B3/8/8/K3R3 w - - 0 1", "Bxf5+")
    assert not a.is_legal(chess.Move.from_uci("g6f5"))
    assert see_move(b, m) == 100
    assert not detect_sacrifice_motif(b, m, a, [])


def test_equal_value_attackers_can_open_different_rays():
    board, move, after = position("2k4K/8/6Q1/5pr1/4Qr2/5R2/8/8 w - - 0 1", "Qgxf5+")
    assert len(list(after.generate_legal_captures(to_mask=chess.BB_F5))) == 2
    assert see_move(board, move) == -700


def test_ep_arrow_and_victim_are_different_squares():
    f = fact_for("7k/8/8/8/3p4/8/4P3/K7 w - - 0 1", "e4", best="Kb1", pv=["dxe3"], wins=(65, 50))
    assert ("d4", "e3") in arrow_edges(f)
    assert ("d4", "e4") not in arrow_edges(f)
    assert any(t.target_squares == ["e4"] for t in f.tactics)


def test_battery_has_two_actual_attackers():
    f = fact_for("4k3/5p2/8/3B4/p7/1Q6/8/6K1 w - - 0 1", "Qc4")
    assert arrow_edges(f) == {("d5", "f7"), ("c4", "a4")}
    assert "电池" in summaries(f.tactics)
    assert set(compact_fact_for_llm(f)["tactics"][0]["attack_edges"]) == arrow_edges(f)


def test_second_attacker_keeps_queen_hanging():
    f = fact_for("7k/8/8/8/8/R1n1n3/7K/3Q4 w - - 0 1", "Rxc3")
    assert "解除" not in summaries(f.intents)
    assert chess.Board(f.fen_after).parse_san("Nxd1") == chess.Move.from_uci("e3d1")


def test_pinned_pawn_cannot_support_outpost():
    f = fact_for("k3r3/5b2/8/8/4PN2/8/8/4K3 w - - 0 1", "Nd5")
    assert "稳固支撑" not in summaries(f.intents)
    assert ("e4", "d5") not in arrow_edges(f)


def test_counterfactual_respects_explicit_chinese_color():
    b, _, _ = position("7k/8/8/8/7n/8/P7/4K1N1 w - - 0 1", "a3")
    for omission in ("不走", "没走"):
        anchor, move = extract_counterfactual_opponent_move(f"如果{omission} a3，黑方 Nf3 有什么威胁？", b, "a3")
        assert anchor.turn == chess.BLACK and move.uci() == "h4f3"


def test_pv_result_matches_full_replay_at_endpoint():
    f = fact_for("r6k/8/8/8/8/8/1K6/2R5 w - - 0 1", "Ra1", best="Rc2",
                 pv="Kg7 Kc2 Kh7 Kb2 Rxa1 Kxa1".split(), wins=(75, 50))
    v = next(v for v in f.variations if v.branch_id == "punishment_line")
    b = chess.Board(v.anchor_fen)
    for token in v.moves_san:
        b.push_san(token)
    assert b.fen() == v.end_fen and b.is_insufficient_material()
    assert v.end_termination == "insufficient_material"


def test_promotion_order_and_checked_underpromotion():
    f = fact_for("7k/8/P7/8/7K/8/1p6/8 w - - 0 1", "a7", pv=["b1=Q", "a8=Q+"])
    assert "带将" in summaries(f.intents) and "抢先" not in summaries(f.intents)


def test_pin_direction_and_promotion_fork_value():
    pin = fact_for("8/8/8/5p1k/R7/8/8/6K1 w - - 0 1", "Ra5")
    assert "横线" in summaries(pin.tactics) and "斜线" not in summaries(pin.tactics)
    f = fact_for("2q1k3/8/3P4/8/8/8/8/K2R4 w - - 0 1", "d7+")
    assert next(t.see_gain_cp for t in f.tactics if t.motif == "fork") == 1700


@pytest.mark.parametrize(("fen","san","motif"), [
    ("2q1k3/4p3/3r4/5N2/8/8/8/4K3 w - - 0 1", "Nxd6+", "fork"),
    ("7r/8/8/3pk3/8/8/3B4/6K1 w - - 0 1", "Bc3+", "skewer"),
])
def test_tactical_payoff_survives_legal_defense(fen, san, motif):
    assert all(t.motif != motif for t in fact_for(fen, san).tactics)


def test_storyboard_matches_purpose_and_actual_drawing_frame():
    f = fact_for("r1bqkb1r/ppp2ppp/2n2n2/3Pp1N1/2B5/8/PPPP1PPP/RNBQK2R b KQkq - 0 5",
                 "Nxd5", best="Na5", pv="Nxf7 Kxf7 Qf3+ Ke6 Nc3".split(), wins=(50, 65))
    beat = {"text": "看这段变化", "anchor": "after_move", "variation_moves": ["Nxf7", "Kxf7", "Qf3+"],
            "apply_shapes_at": "variation_end", "arrows": [{"orig":"g5","dest":"f7","brush":"threatRed"}]}
    out = _sanitize_single_commentary({"headline": "实战", "beats": [dict(beat, purpose="remedy"),
                                                              dict(beat, purpose="punishment")]}, f)
    assert [b.purpose for b in out.beats] == ["punishment"]
    assert [(a.orig, a.dest) for a in out.beats[0].arrows] == [("f3","f7")]


def test_new_mate_below_horizon_threshold():
    f = fact_for("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3",
                 "Nf6", wins=(70,100), mates=(None,1), pv=["Qxf7#"])
    assert f.category == "blunder" and f.mover_win_delta == -30


@pytest.mark.parametrize("fen,san,wins,mates,term", [
    ("7k/8/5K2/8/8/8/7Q/8 b - - 0 1", "Kg8", (93, 99.9), (None, 2), None),
    ("7k/8/8/8/8/8/1q6/K7 w - - 0 1", "Kxb2", (98, 50), (3, None), "insufficient_material"),
])
def test_only_legal_move_cannot_lose_points(fen, san, wins, mates, term):
    board, move, after = position(fen, san)
    assert list(board.legal_moves) == [move]
    before_eval = evaluate(board, wins[0], [move.uci()], mates[0])
    for count in (1, None):
        before_eval.legal_moves_count = count
        f = analyze_transition(ply=board.ply() + 1, board_before=board, move=move,
                               eval_before=before_eval, eval_after=evaluate(after, wins[1], [], mates[1]))
        assert (f.category, f.mover_win_delta, f.mate_distance_change) == ("best", 0, None)
        assert (f.termination_after, f.best_move_san) == (term, san)


def test_board_checkmate_overrides_incomplete_engine_metadata():
    f = fact_for("7k/5K2/8/8/4Q3/8/8/8 w - - 0 1", "Qh1#", wins=(99, 51), mates=(1, None))
    assert (f.category, f.mate_distance_change, f.win_pct_white_after) == ("best", "delivered_mate", 100)
    assert (f.winner_after, f.mate_white_after) == ("white", 0)


def test_repetition_and_fifty_move_rule_use_available_evidence():
    b = chess.Board()
    for san in ("Nf3 Nf6 Ng1 Ng8 " * 3 + "Nf3 Nf6").split():
        b.push_san(san)
    a = b.copy()
    m = a.push_san("Ng1")
    branches, _, _ = compare_critical_branches(b, m, a, pre_pv_uci=[], post_pv_uci=["f6g8","g1f3"])
    assert branches[0].moves_san == ["Ng8"] and branches[0].end_termination == "fivefold_repetition"
    b = chess.Board("7k/7p/8/8/8/8/P7/R5K1 w - - 100 80")
    assert _detect_claimable_draw(b, has_history=False) == "fifty_moves"


def test_king_activity_and_equal_back_rank_trade_do_not_imply_mate():
    f = fact_for("r6k/8/8/8/8/8/P7/6K1 w - - 0 1", "a3", best="a4",
                 pv="Ra7 Kf2 Ra8 Ke3 Ra7".split(), wins=(60,45))
    assert "易位权" not in summaries(f.tactics) and not any(t.motif == "mate_threat" for t in f.tactics)
    _, _, after = position("4r2k/8/8/8/8/8/P4PPP/3RR1K1 w - - 0 1", "a3")
    assert detect_back_rank_weakness(after, chess.WHITE) is None


def test_absolute_mate_survives_compression_and_facts_pass_own_whitelist():
    f = fact_for("7k/8/5K2/8/8/8/8/Q7 b - - 0 1", "Kg8", mates=(2,2))
    assert compact_fact_for_llm(f)["mate_white_after"] == 2
    f = fact_for("7k/8/8/8/8/8/2p5/1N5K w - - 0 1", "Na3")
    assert detect_prose_hallucination(summaries(f.intents), allowed_squares=set(f.referenced_squares),
                                      allows_checkmate=False, allows_stalemate=False) is None


def test_all_effective_actors_in_special_moves():
    f = fact_for("8/5q2/8/R2pP2k/2B5/8/8/K7 w - d6 0 2", "exd6+")
    assert {("a5","h5"),("c4","f7")} <= arrow_edges(f)
    assert all(t.see_gain_cp is None for t in f.tactics if "h5" in t.target_squares)
    f = fact_for("6k1/8/8/5n2/8/8/8/1n2K2R w K - 0 1", "O-O")
    assert {("f1","b1"),("f1","f5")} <= arrow_edges(f)
    f = fact_for("5k2/8/8/8/8/8/8/4K2R w K - 0 1", "O-O+", best="Rh7", pv=["Ke7"], wins=(80,60))
    assert all(a.brush != "threatRed" for a in f.candidate_arrows if a.orig == "f1")


@pytest.mark.parametrize(("fen","san","bad"), [
    ("8/2k5/8/4K3/3rP3/8/8/8 w - - 0 1","Kf6","决定性"),
    ("7k/8/8/8/8/8/R7/7K w - - 0 1","Ra7","弱兵"),
    ("7k/8/8/8/8/8/1b5P/1R4K1 w - - 0 1","Rxb2","兑掉"),
])
def test_positional_claims_require_their_targets(fen, san, bad):
    assert bad not in summaries(fact_for(fen, san).intents)


class LocalReply:
    """Capture the actual director payload and submit a deliberately misframed arrow."""
    def __init__(self):
        self.chat = self.completions = self
        self.payload = {}

    def get_client(self, provider):
        return self

    async def create(self, **kwargs):
        self.payload = json.loads(kwargs["messages"][-1]["content"].split("JSON】：\n")[1])
        reply = {"answer":"请看变化。","arrows":[{"orig":"e7","dest":"e1","brush":"threatRed"}]}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)))])


@pytest.mark.asyncio
@pytest.mark.parametrize("fen,played,hyp,reason", [
    ("7k/8/5K2/8/8/8/7Q/8 b - - 0 1", "Kg8", "白方 Qh7", "必须先应将"),
    ("7k/8/8/8/3p4/8/4P3/K7 w - - 0 1", "e4", "黑方 dxe3", "无法合法走出 dxe3"),
])
async def test_impossible_counterfactual_never_switches_to_played_position(fen, played, hyp, reason):
    b, _, a = position(fen, played)
    local = LocalReply()
    service = PositionQAService(StockfishPool(pool_size=1), local)
    r = await service.ask(PositionAskRequest(base_fen=a.fen(), before_move_fen=b.fen(), last_move_san=played,
                                             question=f"如果没走 {played}，{hyp} 有什么威胁？"))
    assert reason in r.answer and r.analyzed_move_san is None and not r.variation_moves
    assert r.anchor_fen != a.fen() and not local.payload


@pytest.mark.asyncio
@pytest.mark.parametrize("alternative", ["1.e5", "e5"])
async def test_illegal_replacement_stays_with_original_mover(alternative):
    b, _, a = position(chess.STARTING_FEN, "e4")
    service = PositionQAService(StockfishPool(pool_size=1), LocalReply())
    r = await service.ask(PositionAskRequest(base_fen=a.fen(), before_move_fen=b.fen(), last_move_san="e4",
                                             question=f"如果不走 1.e4，改走 {alternative} 呢？"))
    assert "白方无法合法走出 e5" in r.answer and r.analyzed_move_san is None and r.anchor_fen == b.fen()


@pytest.mark.asyncio
async def test_consultation_pv_stops_at_automatic_draw():
    b, m, a = position("7k/7p/8/8/8/8/P7/R5K1 w - - 149 80", "Rb1")
    class FixedPool(StockfishPool):
        async def analyze_board(self, board, **kwargs):
            if board.is_game_over():
                return await super().analyze_board(board, **kwargs)
            return evaluate(b, 50, [m.uci(), a.parse_san("h5").uci()])

    local = LocalReply()
    await PositionQAService(FixedPool(), local).ask(PositionAskRequest(base_fen=b.fen(), question="下一步怎么走？"))
    option = local.payload["top_engine_options"][0]
    assert option["line_san"] == ["Rb1"] and option["end_termination"] == "seventyfive_moves"
    assert local.payload["variations"][0]["moves_san"] == ["Rb1"]


@pytest.mark.asyncio
async def test_qa_capture_retained_mate_frames_and_sequence_perspective():
    pool = StockfishPool(pool_size=1)
    local = LocalReply()
    service = PositionQAService(pool, local)
    try:
        for fen, played, hyp, expected in [
            ("7k/8/8/3n4/5Q2/8/P6P/R3R1K1 w - - 0 1","Qf3","Nxf4","白后"),
            ("7k/4r3/p7/8/8/8/2P2PPP/6K1 w - - 0 1","h3","a5","原有"),
            ("7k/r7/p7/8/8/8/2P2PPP/6K1 w - - 0 1","h3","Re7","Re1#"),
        ]:
            b, _, a = position(fen, played)
            req = PositionAskRequest(base_fen=a.fen(), before_move_fen=b.fen(), last_move_san=played,
                                     question=f"如果没走 {played}，黑方 {hyp} 有什么威胁？")
            response = await service.ask(req)
            assert expected in local.payload["deterministic_threat_conclusion"]
            assert all(chess.Board(response.anchor_fen).piece_at(chess.parse_square(edge.orig)) for edge in response.arrows)
        service._disable_llm = True
        r = await service.ask(req)
        assert r.variation_moves[0] in r.variation_label
        b = chess.Board()
        for san in "e4 e5 Bc4 Nc6".split():
            b.push_san(san)
        r = await service.ask(PositionAskRequest(base_fen=b.fen(), sandbox_moves_san=["Qh5","Nf6","Qxf7#"], question="谁走错？"))
        assert [s.san for s in r.step_results] == ["Qh5","Nf6","Qxf7#"]
        assert r.step_results[1].verdict == "blunder" and "黑方的 Nf6" in r.answer
        b.push_san("Qh5")
        r = await service.ask(PositionAskRequest(base_fen=b.fen(), sandbox_moves_san=["Nf6","Qxf7#"], question="黑方可以吗？"))
        assert r.verdict_mover == "black" and r.verdict == "blunder"
        r = await service.ask(PositionAskRequest(base_fen="7k/7p/8/8/8/8/P7/R5K1 w - - 149 80",
                                                 sandbox_moves_san=["Rb1","h5"], question="可以吗？"))
        assert r.evaluated_sequence_san == ["Rb1"] and r.sandbox_error_index == 1
        service._disable_llm = False
        bare = chess.Board("7k/8/8/8/8/8/8/7K w - - 0 1")
        assert bare.legal_moves.count() == 3
        local.payload = {}
        r = await service.ask(PositionAskRequest(base_fen=bare.fen(), question="能走 Kh2 吗？"))
        assert "子力不足" in r.answer and not r.variation_moves and not r.arrows and local.payload == {}
        history = "Nf3 Nf6 Ng1 Ng8".split() * 4
        b = chess.Board()
        for san in history[:-1]:
            b.push_san(san)
        predecessor = b.fen()
        b.push_san(history[-1])
        kwargs = dict(base_fen=b.fen(), before_move_fen=predecessor, last_move_san="Ng8",
                      position_history={"start_fen": chess.STARTING_FEN, "moves_san": history})
        r = await service.ask(PositionAskRequest(question="现在还可以走 Ng8 吗？", **kwargs))
        assert "五次重复" in r.answer and r.analyzed_move_san is None and local.payload == {}
        r = await service.ask(PositionAskRequest(question="刚才走 Ng8 的结果是什么？", **kwargs))
        assert r.analyzed_move_san == "Ng8" and local.payload["move_fact"]["termination_after"] == "fivefold_repetition"
        r = await service.ask(PositionAskRequest(question="上一步改走 e5 行吗？", **kwargs))
        assert r.analyzed_move_san == "e5" and local.payload["move_fact"].get("termination_after") is None
    finally:
        await pool.close()
