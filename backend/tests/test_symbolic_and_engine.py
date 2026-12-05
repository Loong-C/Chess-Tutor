"""M1 核心单元测试：SEE 静态交换评估、Win% 分类器、战术识别、常规步意图检测与 Stockfish 集成验证。"""
from __future__ import annotations

import chess
import pytest

from app.engine.eco_book import get_eco_book
from app.engine.stockfish_pool import StockfishPool
from app.engine.win_model import (
    EngineLine,
    PositionEval,
    classify_move,
    cp_to_win_pct_white,
)
from app.schemas.move_fact import (
    CommentaryTier,
    GamePhase,
    MoveCategory,
    MoveIntentType,
    TacticalMotifType,
)
from app.symbolic.board_diff import see_move
from app.symbolic.intent_tagger import tag_move_intents
from app.symbolic.tactics_detector import detect_move_tactics


class TestSEE:
    def test_pawn_takes_defended_knight_is_winning(self) -> None:
        # White pawn e4 takes Black knight d5 defended by Black queen d8 -> +200cp
        b = chess.Board("3q2k1/8/8/3n4/4P3/8/8/6K1 w - - 0 1")
        assert see_move(b, chess.Move.from_uci("e4d5")) == 200

    def test_queen_takes_defended_pawn_is_losing(self) -> None:
        # White queen d1 takes Black pawn d5 defended by c6 pawn -> -800cp
        b = chess.Board("6k1/8/2p5/3p4/8/8/8/3Q2K1 w - - 0 1")
        assert see_move(b, chess.Move.from_uci("d1d5")) == -800

    def test_quiet_move_onto_pawn_attacked_square_is_negative(self) -> None:
        # White knight moves to g5 attacked by h6 pawn (undefended) -> -300cp
        b = chess.Board("6k1/8/7p/8/8/5N2/8/6K1 w - - 0 1")
        assert see_move(b, chess.Move.from_uci("f3g5")) == -300

    def test_xray_battery_on_file(self) -> None:
        # White R+Q battery on d1/d2 vs Black R on d8 defending d5 pawn -> R takes d5, R takes R, Q takes R = +100
        b = chess.Board("3r2k1/8/8/3p4/8/8/3R4/3Q2K1 w - - 0 1")
        assert see_move(b, chess.Move.from_uci("d2d5")) == 100


class TestWinModel:
    def test_logistic_curve_symmetry(self) -> None:
        assert cp_to_win_pct_white(0, None) == 50.0
        w_pos = cp_to_win_pct_white(300, None)
        w_neg = cp_to_win_pct_white(-300, None)
        assert 70.0 < w_pos < 80.0
        assert abs((w_pos + w_neg) - 100.0) < 0.05

    def test_horizon_consistency_prevents_false_loss_on_best_move(self) -> None:
        ev_before = PositionEval(
            fen="start",
            lines=[
                EngineLine(1, 40, None, cp_to_win_pct_white(40, None), ["e2e4"]),
                EngineLine(2, 20, None, cp_to_win_pct_white(20, None), ["d2d4"]),
            ],
        )
        # Depth+1 after playing PV1[0] drops slightly to +15cp
        ev_after = PositionEval(
            fen="after",
            lines=[EngineLine(1, 15, None, cp_to_win_pct_white(15, None), ["e7e5"])],
        )
        cat, tier, delta, _ = classify_move(
            ply=15,
            mover="white",
            played_uci="e2e4",
            eval_before=ev_before,
            eval_after=ev_after,
            opening=None,
        )
        assert delta == 0.0
        assert cat == MoveCategory.BEST
        assert tier == CommentaryTier.CONCISE

    def test_great_only_move_and_brilliant_sacrifice(self) -> None:
        ev_before = PositionEval(
            fen="b",
            lines=[
                EngineLine(1, 250, None, cp_to_win_pct_white(250, None), ["d1b8"]),
                EngineLine(2, -100, None, cp_to_win_pct_white(-100, None), ["d1d2"]),
            ],
        )
        ev_after = PositionEval(
            fen="a",
            lines=[EngineLine(1, 260, None, cp_to_win_pct_white(260, None), ["d7b8"])],
        )
        cat_great, tier_great, _, gap = classify_move(
            ply=31,
            mover="white",
            played_uci="d1b8",
            eval_before=ev_before,
            eval_after=ev_after,
            opening=None,
            is_sacrifice=False,
        )
        assert gap > 20.0
        assert cat_great == MoveCategory.GREAT
        assert tier_great == CommentaryTier.CRITICAL

        cat_bril, tier_bril, _, _ = classify_move(
            ply=31,
            mover="white",
            played_uci="d1b8",
            eval_before=ev_before,
            eval_after=ev_after,
            opening=None,
            is_sacrifice=True,
        )
        assert cat_bril == MoveCategory.BRILLIANT
        assert tier_bril == CommentaryTier.CRITICAL


class TestTacticsDetector:
    def test_knight_fork_king_and_queen(self) -> None:
        # White knight jumps f5 -> d6 forking Black king e8 and Black queen c8
        b_before = chess.Board("2q1k3/8/8/5N2/8/8/8/4K3 w - - 0 1")
        mv = chess.Move.from_uci("f5d6")
        b_after = b_before.copy()
        b_after.push(mv)
        facts, arrows = detect_move_tactics(b_before, mv, b_after)
        motifs = {f.motif for f in facts}
        assert TacticalMotifType.FORK in motifs
        assert len(arrows) >= 2

    def test_relative_pin_bishop_pins_knight_to_queen(self) -> None:
        # White bishop c1 -> g5 pinning Black knight f6 to Black queen d8
        b_before = chess.Board("r1bqk2r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4")
        mv = chess.Move.from_uci("c1g5")
        b_after = b_before.copy()
        b_after.push(mv)
        facts, _ = detect_move_tactics(b_before, mv, b_after)
        assert any(f.motif == TacticalMotifType.RELATIVE_PIN for f in facts)

    def test_discovered_check(self) -> None:
        # White rook e1 behind knight e4; knight moves e4 -> f6 revealing check on Black king e8
        b_before = chess.Board("4k3/8/8/8/4N3/8/8/4R1K1 w - - 0 1")
        mv = chess.Move.from_uci("e4f6")
        b_after = b_before.copy()
        b_after.push(mv)
        facts, _ = detect_move_tactics(b_before, mv, b_after)
        assert any(
            f.motif in (TacticalMotifType.DISCOVERED_CHECK, TacticalMotifType.DOUBLE_CHECK)
            for f in facts
        )


class TestIntentTagger:
    def test_h3_prophylaxis_restricts_bg4_and_creates_luft(self) -> None:
        # Classic Italian position where Black has c8 bishop able to play Bg4
        b_before = chess.Board(
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 9"
        )
        mv = chess.Move.from_uci("h2h3")
        b_after = b_before.copy()
        b_after.push(mv)
        intents, arrows = tag_move_intents(b_before, mv, b_after, phase=GamePhase.OPENING)
        intent_types = [i.intent for i in intents]
        assert MoveIntentType.PROPHYLAXIS_RESTRICT in intent_types
        assert MoveIntentType.PROPHYLAXIS_LUFT in intent_types
        assert any(a.orig == "h3" and a.dest == "g4" for a in arrows)

    def test_seize_open_file(self) -> None:
        # e-file completely open, White plays Rf1-e1
        b_before = chess.Board("r4rk1/ppp2ppp/2n5/8/8/2N5/PPP2PPP/R4RK1 w - - 0 15")
        mv = chess.Move.from_uci("f1e1")
        b_after = b_before.copy()
        b_after.push(mv)
        intents, _ = tag_move_intents(b_before, mv, b_after, phase=GamePhase.MIDDLEGAME)
        assert intents[0].intent == MoveIntentType.SEIZE_OPEN_FILE

    def test_outpost_occupation(self) -> None:
        # White knight lands on d5 supported by c4 pawn with no Black c/e pawns ahead
        b_before = chess.Board("r4rk1/pp3ppp/8/8/2P5/2N5/PP3PPP/R4RK1 w - - 0 18")
        mv = chess.Move.from_uci("c3d5")
        b_after = b_before.copy()
        b_after.push(mv)
        intents, _ = tag_move_intents(b_before, mv, b_after, phase=GamePhase.MIDDLEGAME)
        assert any(i.intent == MoveIntentType.OUTPOST_OCCUPATION for i in intents)

    def test_maneuver_detected_from_pv(self) -> None:
        # White Nbd2->f1 preparing Nf1->g3 in post_pv_uci
        b_before = chess.Board(
            "r1bqr1k1/1pp2ppp/p1np1n2/8/2B1P3/1P1P1N1P/PB1N1PP1/R2QR1K1 w - - 1 12"
        )
        mv = chess.Move.from_uci("d2f1")
        b_after = b_before.copy()
        b_after.push(mv)
        intents, arrows = tag_move_intents(
            b_before,
            mv,
            b_after,
            phase=GamePhase.MIDDLEGAME,
            post_pv_uci=["c8e6", "f1g3"],
        )
        assert any(i.intent == MoveIntentType.MANEUVER_REPOSITION for i in intents)
        assert any(a.orig == "f1" and a.dest == "g3" for a in arrows)


@pytest.mark.asyncio
async def test_stockfish_pool_and_eco_book_integration() -> None:
    eco = get_eco_book()
    assert eco.size > 3000

    b = chess.Board()
    for san in ("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"):
        b.push_san(san)
    opening = eco.lookup(b)
    assert opening is not None
    assert opening.eco.startswith("C5")

    pool = StockfishPool(pool_size=1)
    await pool.start()
    try:
        ev = await pool.analyze_fen(b.fen(), depth=12, multipv=2, movetime_ms=200)
        assert len(ev.lines) >= 2
        assert 40.0 <= ev.win_pct_white <= 65.0
        assert ev.best_move_uci
    finally:
        await pool.close()
