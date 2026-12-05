"""M2/M3 后端核心测试：软边界分段、防幻觉校验护栏（恶意坐标/非法支线清洗）、兜底降级与 API 路由。"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import chess
from fastapi.testclient import TestClient

from app.director.chunker import build_chunks
from app.director.fallback import build_fallback_commentary
from app.director.validator import validate_and_sanitize_chunk
from app.main import create_app
from app.repositories.game_repo import CachedGameRecord, LocalJsonGameRepository
from app.schemas.game import GameHeaders, PlySnapshot
from app.schemas.move_fact import (
    ArrowBrush,
    CandidateArrow,
    CommentaryTier,
    GamePhase,
    MoveCategory,
    MoveFact,
    VariationBranch,
)


def _make_blunder_fact() -> MoveFact:
    # White plays 14. Ng5?? allowing 14...Qxd4 (hanging pawn)
    b_before = chess.Board("r2q1rk1/pp2bppp/2n1pn2/8/2BP4/2N2N1P/PP3PP1/R1BQ1RK1 w - - 1 14")
    mv = chess.Move.from_uci("f3g5")
    b_after = b_before.copy()
    b_after.push(mv)

    return MoveFact(
        ply=27,
        move_number=14,
        mover="white",
        san="Ng5",
        uci="f3g5",
        fen_before=b_before.fen(),
        fen_after=b_after.fen(),
        game_phase=GamePhase.MIDDLEGAME,
        eval_cp_white_before=35,
        eval_cp_white_after=-265,
        win_pct_white_before=53.2,
        win_pct_white_after=27.4,
        mover_win_delta=-25.8,
        uniqueness_gap_win_pct=1.4,
        category=MoveCategory.BLUNDER,
        tier=CommentaryTier.CRITICAL,
        best_move_uci="c1e3",
        best_move_san="Be3",
        is_top_engine_choice=False,
        variations=[
            VariationBranch(
                branch_id="punishment_line",
                anchor="after_move",
                anchor_fen=b_after.fen(),
                moves_uci=["d8d4", "d1d4", "c6d4"],
                moves_san=["Qxd4", "Qxd4", "Nxd4"],
                end_fen=b_after.fen(),
                material_diff_mover_cp=-100,
                summary="黑方吃掉 d4 兵",
            ),
            VariationBranch(
                branch_id="best_line",
                anchor="before_move",
                anchor_fen=b_before.fen(),
                moves_uci=["c1e3", "a7a6"],
                moves_san=["Be3", "a6"],
                end_fen=b_before.fen(),
                material_diff_mover_cp=0,
                summary="白方 Be3 稳固护兵",
            ),
        ],
        candidate_arrows=[
            CandidateArrow(id="A1", orig="d8", dest="d4", brush=ArrowBrush.THREAT_RED, reason="黑后吃 d4"),
            CandidateArrow(id="A2", orig="c1", dest="e3", brush=ArrowBrush.BEST_GREEN, reason="最佳 Be3"),
        ],
        referenced_squares=["f3", "g5", "d8", "d4", "c6", "d1", "c1", "e3", "a7", "a6"],
    )


class TestAntiHallucinationValidator:
    def test_strips_hallucinated_arrows_and_truncates_illegal_variation(self) -> None:
        fact = _make_blunder_fact()
        malicious_llm = {
            "chunk_summary": {"narrative_arc": "白方中局失误"},
            "commentaries": [
                {
                    "ply": 27,
                    "tier": "critical",
                    "headline": "Ng5 漏看 d4 中心兵失守。",
                    "arrows": [
                        {"orig": "d8", "dest": "d4", "brush": "threatRed"},
                        {"orig": "h1", "dest": "a8", "brush": "threatRed"},  # 幻觉坐标，不在白名单
                        {"orig": "z9", "dest": "a1", "brush": "bestGreen"},  # 非法格名
                    ],
                    "highlights": [
                        {"square": "d4", "role": "threatSq"},
                        {"square": "h8", "role": "warnSq"},  # 幻觉高亮
                    ],
                    "beats": [
                        {
                            "beat_index": 0,
                            "purpose": "punishment",
                            "title": "黑方反击",
                            "text": "黑方立即 14...Qxd4 吃兵。",
                            "anchor": "after_move",
                            # 前 2 步合法（含多余回合前缀），第 3 步 Kh1!! 完全非法
                            "variation_moves": ["14...Qxd4", "15. Qxd4", "Kh1"],
                            "arrows": [
                                {"orig": "d8", "dest": "d4", "brush": "threatRed"},
                                {"orig": "a1", "dest": "h8", "brush": "threatRed"},
                            ],
                            "highlights": [{"square": "d4", "role": "threatSq"}],
                        },
                        {
                            "beat_index": 1,
                            "purpose": "remedy",
                            "title": "正解 Be3",
                            "text": "应该改走 Be3。",
                            "anchor": "before_move",
                            # 首步即非法，必须自动替换为官方引擎 best_line ["Be3", "a6"]
                            "variation_moves": ["Qxh7#"],
                            "arrows": [{"orig": "c1", "dest": "e3", "brush": "bestGreen"}],
                            "highlights": [],
                        },
                    ],
                }
            ],
        }

        out = validate_and_sanitize_chunk(chunk_id=0, facts=[fact], raw_llm_output=malicious_llm)
        assert len(out.commentaries) == 1
        c = out.commentaries[0]
        assert c.degraded_fallback is False
        # 幻觉箭头 h1->a8 与 z9->a1 被过滤，只保留合法 d8->d4
        assert [(a.orig, a.dest) for a in c.arrows] == [("d8", "d4")]
        assert [h.square for h in c.highlights] == ["d4"]

        # Beat 0: 清洗回合前缀并截断非法第 3 步
        assert c.beats[0].variation_moves == ["Qxd4", "Qxd4"]
        assert [(a.orig, a.dest) for a in c.beats[0].arrows] == [("d8", "d4")]

        # Beat 1: 首步非法自动回退至引擎验证过的 best_line
        assert c.beats[1].variation_moves == ["Be3", "a6"]

    def test_deterministic_fallback_on_llm_failure(self) -> None:
        fact = _make_blunder_fact()
        out = validate_and_sanitize_chunk(chunk_id=0, facts=[fact], raw_llm_output=None)
        c = out.commentaries[0]
        assert c.degraded_fallback is True
        assert c.tier == "critical"
        assert len(c.beats) == 3
        assert c.beats[1].variation_moves == ["Qxd4", "Qxd4", "Nxd4"]
        assert c.beats[2].anchor == "before_move"
        assert c.beats[2].variation_moves == ["Be3", "a6"]


class TestChunkerAndCache:
    def test_soft_boundary_does_not_split_capture_recapture(self) -> None:
        base_fact = _make_blunder_fact()
        facts = []
        for ply in range(1, 26):
            san = "Qxd4" if ply in (12, 13) else "Nf3"
            uci = "d8d4" if ply == 12 else ("d1d4" if ply == 13 else "g1f3")
            facts.append(
                base_fact.model_copy(
                    update={"ply": ply, "move_number": (ply + 1) // 2, "san": san, "uci": uci}
                )
            )
        chunks = build_chunks(facts, first_chunk_size=12, normal_chunk_size=12)
        # Ply 12 & 13 是同格 d4 吃子反吃，首段应自动延展至 13
        assert chunks[0] == (1, 13)
        assert chunks[1] == (14, 25)

    def test_local_json_cache_roundtrip(self) -> None:
        test_dir = Path(__file__).resolve().parent.parent / ".pytest_cache" / f"repo_{uuid.uuid4().hex[:8]}"
        test_dir.mkdir(parents=True, exist_ok=True)
        try:
            repo = LocalJsonGameRepository(cache_dir=test_dir)
            fact = _make_blunder_fact()
            comm = build_fallback_commentary(fact, degraded=False)
            rec = CachedGameRecord(
                pgn_hash="abc123",
                persona="gentle_mentor",
                headers=GameHeaders(white="A", black="B"),
                plies=[PlySnapshot(ply=0, move_number=0, fen=chess.STARTING_FEN)],
                facts={27: fact},
                commentaries={27: comm},
            )
            repo.save_cached(rec)
            loaded = repo.get_cached("abc123", "gentle_mentor")
            assert loaded is not None
            assert loaded.commentaries[27].headline == comm.headline
            assert repo.get_cached("abc123", "sharp_gm") is None
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)


class TestFastAPIRoutes:
    def test_health_samples_personas_and_invalid_pgn(self) -> None:
        app = create_app()
        with TestClient(app) as client:
            h = client.get("/api/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            samples = client.get("/api/samples")
            assert samples.status_code == 200
            assert len(samples.json()) >= 4

            personas = client.get("/api/personas")
            assert personas.status_code == 200
            assert any(p["id"] == "gentle_mentor" for p in personas.json())

            bad = client.post("/api/games", json={"pgn": "   "})
            assert bad.status_code == 400
