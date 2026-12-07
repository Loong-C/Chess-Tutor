"""
ReviewPipelineOrchestrator：
实现 Wave 0 (同步秒开) -> Wave 1 (前 12 半回合高优直推 LLM) -> Wave 2 (后台全盘引擎评估)
-> Wave 3 (软边界滚动分段 LLM + 跨段点击动态插队) 的完整异步复盘编排。
"""
from __future__ import annotations

import asyncio
import io
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Literal, Optional

import chess
import chess.pgn

from app.director.chunker import build_chunks, build_symbolic_context_header
from app.director.llm_client import LLMDirectorClient
from app.engine.eco_book import get_eco_book
from app.engine.stockfish_pool import StockfishPool, get_stockfish_pool, validate_chess_board
from app.engine.win_model import PositionEval
from app.repositories.game_repo import (
    CachedGameRecord,
    LocalJsonGameRepository,
    compute_game_hash,
    get_game_repo,
)
from app.schemas.commentary import ChunkSummary, MoveCommentary
from app.schemas.game import (
    GameDetailResponse,
    GameHeaders,
    GameImportResponse,
    PlySnapshot,
)
from app.schemas.move_fact import MoveFact, OpeningInfo
from app.symbolic.extractor import analyze_transition

logger = logging.getLogger(__name__)


@dataclass
class GameSession:
    game_id: str
    pgn_hash: str
    persona: str
    model: str
    cached: bool
    headers: GameHeaders
    boards: list[chess.Board]
    moves: list[chess.Move]
    openings: list[Optional[OpeningInfo]]
    plies: list[PlySnapshot]
    status: Literal["queued", "analyzing", "completed", "error"] = "queued"
    error_message: Optional[str] = None

    evals: dict[int, PositionEval] = field(default_factory=dict)
    facts: dict[int, MoveFact] = field(default_factory=dict)
    commentaries: dict[int, MoveCommentary] = field(default_factory=dict)
    chunk_summaries: dict[int, ChunkSummary] = field(default_factory=dict)

    # 动态插队控制
    priority_plies: list[int] = field(default_factory=list)
    subscribers: list[asyncio.Queue[dict[str, Any]]] = field(default_factory=list)
    bg_task: Optional[asyncio.Task[None]] = None

    def broadcast(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {"event": event_type, "data": data}
        for q in list(self.subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def to_import_response(self) -> GameImportResponse:
        return GameImportResponse(
            game_id=self.game_id,
            pgn_hash=self.pgn_hash,
            model=self.model,
            cached=self.cached,
            status=self.status,
            total_plies=len(self.moves),
            headers=self.headers,
            plies=self.plies,
            facts=self.facts,
            commentaries=self.commentaries,
        )

    def to_detail_response(self) -> GameDetailResponse:
        return GameDetailResponse(
            game_id=self.game_id,
            pgn_hash=self.pgn_hash,
            model=self.model,
            cached=self.cached,
            status=self.status,
            total_plies=len(self.moves),
            headers=self.headers,
            plies=self.plies,
            facts=self.facts,
            commentaries=self.commentaries,
            analyzed_plies=len(self.facts),
            commented_plies=len(self.commentaries),
            error_message=self.error_message,
        )


def parse_pgn_mainline(
    pgn_text: str,
) -> tuple[GameHeaders, list[chess.Board], list[chess.Move], list[Optional[OpeningInfo]], list[PlySnapshot]]:
    """Wave 0：毫秒级解析 PGN、校验合法性并完成离线 ECO 开局库匹配。"""
    cleaned = pgn_text.strip()
    if not cleaned:
        raise ValueError("PGN 内容不能为空")

    game = chess.pgn.read_game(io.StringIO(cleaned))
    if game is None:
        raise ValueError("无法解析该 PGN 格式，请检查棋谱是否完整")

    if game.errors:
        raise ValueError("PGN 包含无法合法回放的着法")
    board = game.board()
    validate_chess_board(board, "起始盘面 FEN")
    moves = list(game.mainline_moves())
    if not moves:
        raise ValueError("棋谱中未包含任何有效着法")
    if len(moves) > 300:
        raise ValueError("单盘对局暂不支持超过 300 个半回合（150 回合）")

    # 保留完整着法栈（stack=True），确保三次可申请/五次自动重复和棋历史不丢失
    boards: list[chess.Board] = [board.copy(stack=True)]
    sans: list[str] = []
    for mv in moves:
        if board.is_game_over(claim_draw=False):
            raise ValueError("PGN 在自动终局后仍有着法")
        if not bool(mv) or mv == chess.Move.null() or not board.is_legal(mv):
            raise ValueError(f"棋谱包含非法着法：{mv.uci()}")
        sans.append(board.san(mv))
        board.push(mv)
        boards.append(board.copy(stack=True))

    eco_book = get_eco_book()
    openings, deepest_opening = eco_book.annotate_mainline(boards[1:])

    plies: list[PlySnapshot] = [
        PlySnapshot(
            ply=0,
            move_number=0,
            mover=None,
            san=None,
            uci=None,
            from_sq=None,
            to_sq=None,
            fen=boards[0].fen(),
            opening=None,
        )
    ]
    for idx, mv in enumerate(moves):
        ply = idx + 1
        mover: Literal["white", "black"] = "white" if boards[idx].turn == chess.WHITE else "black"
        plies.append(
            PlySnapshot(
                ply=ply,
                move_number=boards[idx].fullmove_number,
                mover=mover,
                san=sans[idx],
                uci=mv.uci(),
                from_sq=chess.square_name(mv.from_square),
                to_sq=chess.square_name(mv.to_square),
                fen=boards[idx + 1].fen(),
                opening=openings[idx],
            )
        )

    h = game.headers
    headers = GameHeaders(
        white=h.get("White", "White") or "White",
        black=h.get("Black", "Black") or "Black",
        result=h.get("Result", "*") or "*",
        event=h.get("Event", "") or "",
        date=h.get("Date", "") or "",
        white_elo=h.get("WhiteElo") if h.get("WhiteElo") not in (None, "", "?") else None,
        black_elo=h.get("BlackElo") if h.get("BlackElo") not in (None, "", "?") else None,
        eco=deepest_opening.eco if deepest_opening else (h.get("ECO") or None),
        opening_name_zh=deepest_opening.name_zh if deepest_opening else None,
        opening_name_en=deepest_opening.name_en if deepest_opening else None,
    )
    return headers, boards, moves, openings, plies


class ReviewOrchestrator:
    def __init__(
        self,
        pool: Optional[StockfishPool] = None,
        repo: Optional[LocalJsonGameRepository] = None,
        llm_client: Optional[LLMDirectorClient] = None,
    ) -> None:
        self._pool = pool or get_stockfish_pool()
        self._repo = repo or get_game_repo()
        self._llm = llm_client or LLMDirectorClient()
        self._sessions: dict[str, GameSession] = {}

    def get_session(self, game_id: str) -> Optional[GameSession]:
        return self._sessions.get(game_id)

    async def import_game(
        self,
        pgn_text: str,
        *,
        force_reanalyze: bool = False,
        persona: str = "gentle_mentor",
        model: str = "gemini-4-hydrogen",
    ) -> GameSession:
        headers, boards, moves, openings, plies = parse_pgn_mainline(pgn_text)
        pgn_hash = compute_game_hash(boards[0].fen(), [m.uci() for m in moves])
        game_id = uuid.uuid4().hex[:12]

        # 检查按 (pgn_hash, model, persona) 隔离的本地缓存（0 秒瞬开，且切换模型互不覆盖）
        if not force_reanalyze:
            cached_rec = self._repo.get_cached(pgn_hash, persona, model)
            if cached_rec is not None and len(cached_rec.commentaries) == len(moves):
                session = GameSession(
                    game_id=game_id,
                    pgn_hash=pgn_hash,
                    persona=persona,
                    model=model,
                    cached=True,
                    headers=cached_rec.headers,
                    boards=boards,
                    moves=moves,
                    openings=openings,
                    plies=cached_rec.plies,
                    status="completed",
                    facts=cached_rec.facts,
                    commentaries=cached_rec.commentaries,
                )
                self._sessions[game_id] = session
                return session

        session = GameSession(
            game_id=game_id,
            pgn_hash=pgn_hash,
            persona=persona,
            model=model,
            cached=False,
            headers=headers,
            boards=boards,
            moves=moves,
            openings=openings,
            plies=plies,
            status="analyzing",
        )
        self._sessions[game_id] = session
        session.bg_task = asyncio.create_task(self._run_pipeline(session))
        return session

    def prioritize_ply(self, game_id: str, ply: int) -> bool:
        session = self._sessions.get(game_id)
        if not session or session.status == "completed":
            return False
        if ply in session.commentaries:
            return False
        if ply not in session.priority_plies:
            session.priority_plies.insert(0, ply)
        return True

    async def _evaluate_board_range(
        self, session: GameSession, start_board_idx: int, end_board_idx: int
    ) -> None:
        items = [
            (
                i,
                session.boards[i],
                (i > 0 and session.openings[i - 1] is not None),
            )
            for i in range(start_board_idx, end_board_idx + 1)
            if i not in session.evals
        ]
        if not items:
            return
        batch_evals = await self._pool.analyze_board_batch(items, has_history=True)
        session.evals.update(batch_evals)

    def _extract_facts_range(
        self, session: GameSession, start_ply: int, end_ply: int
    ) -> list[MoveFact]:
        extracted: list[MoveFact] = []
        for ply in range(start_ply, end_ply + 1):
            if ply in session.facts:
                extracted.append(session.facts[ply])
                continue
            idx = ply - 1
            fact = analyze_transition(
                ply=ply,
                board_before=session.boards[idx],
                move=session.moves[idx],
                eval_before=session.evals[idx],
                eval_after=session.evals[idx + 1],
                opening=session.openings[idx],
            )
            session.facts[ply] = fact
            extracted.append(fact)
        return extracted

    async def _generate_and_emit_chunk(
        self,
        session: GameSession,
        chunk_id: int,
        start_ply: int,
        end_ply: int,
    ) -> None:
        chunk_facts = [session.facts[p] for p in range(start_ply, end_ply + 1)]
        prior_facts = [session.facts[p] for p in range(1, start_ply) if p in session.facts]
        prev_summary = session.chunk_summaries.get(chunk_id - 1)
        symbolic_ctx = build_symbolic_context_header(
            prior_facts,
            session.headers,
            initial_board=session.boards[0] if session.boards else None,
            initial_eval=session.evals.get(0),
        )

        output = await self._llm.generate_chunk(
            chunk_id=chunk_id,
            facts=chunk_facts,
            headers=session.headers,
            persona_id=session.persona,
            prev_summary=prev_summary,
            symbolic_context=symbolic_ctx,
            model_id=session.model,
        )
        session.chunk_summaries[chunk_id] = output.chunk_summary
        for comm in output.commentaries:
            session.commentaries[comm.ply] = comm

        session.broadcast(
            "commentary_chunk",
            {
                "chunk_id": chunk_id,
                "ply_range": [start_ply, end_ply],
                "commentaries": [c.model_dump() for c in output.commentaries],
                "commented_plies": len(session.commentaries),
                "total_plies": len(session.moves),
            },
        )

    async def _run_pipeline(self, session: GameSession) -> None:
        total = len(session.moves)
        try:
            # === Wave 1：高优首段切片（最多前 12 个半回合）===
            first_end = min(total, 12)
            # 若第 12 步是吃子且第 13 步同格反吃，顺延 1 步避免截断首段兑子
            if first_end < total:
                san12 = session.plies[first_end].san or ""
                san13 = session.plies[first_end + 1].san or ""
                uci12 = session.plies[first_end].uci or ""
                uci13 = session.plies[first_end + 1].uci or ""
                if "x" in san12 and "x" in san13 and uci12[2:4] == uci13[2:4]:
                    first_end += 1

            await self._evaluate_board_range(session, 0, first_end)
            wave1_facts = self._extract_facts_range(session, 1, first_end)
            session.broadcast(
                "eval_batch",
                {
                    "facts": [f.model_dump() for f in wave1_facts],
                    "analyzed_plies": len(session.facts),
                    "total_plies": total,
                },
            )

            # 并发启动：Chunk 0 极速 LLM 解说 + Wave 2 后台全盘引擎评估
            chunk0_task = asyncio.create_task(
                self._generate_and_emit_chunk(session, 0, 1, first_end)
            )

            async def _sweep_remaining_engine() -> None:
                batch_size = 8
                cursor = first_end + 1
                while cursor <= total:
                    b_end = min(total, cursor + batch_size - 1)
                    await self._evaluate_board_range(session, cursor, b_end)
                    new_facts = self._extract_facts_range(session, cursor, b_end)
                    session.broadcast(
                        "eval_batch",
                        {
                            "facts": [f.model_dump() for f in new_facts],
                            "analyzed_plies": len(session.facts),
                            "total_plies": total,
                        },
                    )
                    cursor = b_end + 1

            wave2_task = asyncio.create_task(_sweep_remaining_engine())
            await asyncio.gather(chunk0_task, wave2_task)

            # === Wave 3：剩余分段滚动生成 + 支持跨段点击动态插队 ===
            if first_end < total:
                all_facts_ordered = [session.facts[p] for p in range(1, total + 1)]
                all_chunks = build_chunks(
                    all_facts_ordered, first_chunk_size=first_end, normal_chunk_size=14
                )
                pending: list[tuple[int, int, int]] = [
                    (cid, s, e)
                    for cid, (s, e) in enumerate(all_chunks)
                    if cid > 0
                ]

                while pending:
                    chosen_idx = 0
                    # 检查玩家是否点击了未生成的远端回合，若有则将该段提至队首
                    while session.priority_plies:
                        target_ply = session.priority_plies.pop(0)
                        found = next(
                            (i for i, (_, s, e) in enumerate(pending) if s <= target_ply <= e),
                            None,
                        )
                        if found is not None:
                            chosen_idx = found
                            break

                    cid, s_ply, e_ply = pending.pop(chosen_idx)
                    await self._generate_and_emit_chunk(session, cid, s_ply, e_ply)

            session.status = "completed"

            # 仅当至少存在非降级的有效 LLM 解说（或未配置 Key 时的离线模式排除）时写入持久化缓存
            non_degraded_count = sum(
                1 for c in session.commentaries.values() if not c.degraded_fallback
            )
            if non_degraded_count > 0:
                self._repo.save_cached(
                    CachedGameRecord(
                        pgn_hash=session.pgn_hash,
                        persona=session.persona,
                        model=session.model,
                        headers=session.headers,
                        plies=session.plies,
                        facts=session.facts,
                        commentaries=session.commentaries,
                    )
                )

            session.broadcast(
                "done",
                {
                    "game_id": session.game_id,
                    "status": "completed",
                    "total_plies": total,
                },
            )
        except Exception as exc:
            logger.exception("Pipeline failed for game %s", session.game_id)
            session.status = "error"
            session.error_message = str(exc)
            session.broadcast("error", {"message": str(exc)})

    async def subscribe_sse(self, game_id: str) -> AsyncGenerator[dict[str, Any], None]:
        """SSE 增量订阅：首帧先下发当前已就绪的 sync_state 快照，彻底消除竞态丢事件问题。"""
        session = self._sessions.get(game_id)
        if session is None:
            yield {"event": "error", "data": {"message": "对局会话不存在或已过期"}}
            return

        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        session.subscribers.append(queue)
        try:
            # 1. 首帧全量同步当前已完成的 facts 与 commentaries
            yield {
                "event": "sync_state",
                "data": {
                    "status": session.status,
                    "analyzed_plies": len(session.facts),
                    "commented_plies": len(session.commentaries),
                    "total_plies": len(session.moves),
                    "facts": [f.model_dump() for f in session.facts.values()],
                    "commentaries": [c.model_dump() for c in session.commentaries.values()],
                },
            }
            if session.status in ("completed", "error"):
                yield {
                    "event": "done" if session.status == "completed" else "error",
                    "data": {
                        "game_id": session.game_id,
                        "status": session.status,
                        "message": session.error_message,
                    },
                }
                return

            # 2. 持续监听增量事件并附带心跳保活
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield msg
                    if msg.get("event") in ("done", "error"):
                        break
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": {"status": session.status}}
                    if session.status in ("completed", "error"):
                        break
        finally:
            if queue in session.subscribers:
                session.subscribers.remove(queue)


_global_orchestrator: Optional[ReviewOrchestrator] = None


def get_orchestrator() -> ReviewOrchestrator:
    global _global_orchestrator
    if _global_orchestrator is None:
        _global_orchestrator = ReviewOrchestrator()
    return _global_orchestrator
