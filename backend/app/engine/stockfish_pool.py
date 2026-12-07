"""
Stockfish 异步常驻进程池（Windows 稳定实现）：
- 使用多个常驻 chess.engine.SimpleEngine 进程 + asyncio.Queue 复用与 asyncio.to_thread 调度
- 彻底避免 Windows SelectorEventLoop 下 asyncio subprocess 的兼容性问题，同时保持真正的多核并行
- 自动处理终局盘面（将死/逼和/子力不足）与异常进程自愈重启
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

import chess
import chess.engine

from app.config import get_settings
from app.engine.win_model import EngineLine, PositionEval, cp_to_win_pct_white

logger = logging.getLogger(__name__)


TERMINATION_NAMES: dict[chess.Termination, str] = {
    chess.Termination.CHECKMATE: "checkmate",
    chess.Termination.STALEMATE: "stalemate",
    chess.Termination.INSUFFICIENT_MATERIAL: "insufficient_material",
    chess.Termination.SEVENTYFIVE_MOVES: "seventyfive_moves",
    chess.Termination.FIVEFOLD_REPETITION: "fivefold_repetition",
    chess.Termination.FIFTY_MOVES: "fifty_moves",
    chess.Termination.THREEFOLD_REPETITION: "threefold_repetition",
}


def validate_chess_board(board: chess.Board, label: str = "FEN") -> None:
    """严格校验盘面符合国际象棋规则（杜绝缺王、底线兵、对方已被将等无效 FEN 进入引擎）。"""
    status = board.status()
    if status != chess.STATUS_VALID:
        raise ValueError(f"规则无效的{label}（status={int(status)}，请检查双方王与棋子摆放是否合法）")


def count_position_repetitions(board: chess.Board) -> int:
    """基于棋盘完整着法栈统计当前局面的历史重复次数（至少为 1）。"""
    if not board.move_stack:
        return 1
    target_key = board._transposition_key()
    probe = board.copy(stack=True)
    count = 1
    while probe.move_stack:
        probe.pop()
        if probe._transposition_key() == target_key:
            count += 1
    return count


def _detect_claimable_draw(board: chess.Board, *, has_history: bool) -> Optional[str]:
    if not has_history:
        return None
    if board.can_claim_threefold_repetition():
        return "threefold_repetition"
    if board.can_claim_fifty_moves():
        return "fifty_moves"
    return None


def _evaluate_terminal(board: chess.Board, *, has_history: bool = False) -> Optional[PositionEval]:
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return None

    fen = board.fen()
    term_str = TERMINATION_NAMES.get(outcome.termination, outcome.termination.name.lower())
    legal_count = board.legal_moves.count()
    rep_count = count_position_repetitions(board) if has_history else None
    claimable = _detect_claimable_draw(board, has_history=has_history)

    if outcome.termination == chess.Termination.CHECKMATE:
        winner = "white" if outcome.winner is True else "black"
        win_white = 100.0 if winner == "white" else 0.0
        return PositionEval(
            fen=fen,
            lines=[
                EngineLine(
                    multipv=1,
                    cp_white=None,
                    mate_white=0,
                    win_pct_white=win_white,
                    pv_uci=[],
                )
            ],
            is_terminal=True,
            terminal_winner=winner,
            termination=term_str,
            legal_moves_count=legal_count,
            repetition_count=rep_count,
            claimable_draw=claimable,
        )

    # 逼和、子力不足、五次重复、七十五步规则等均判和，并完整传递终局原因
    return PositionEval(
        fen=fen,
        lines=[
            EngineLine(
                multipv=1,
                cp_white=0,
                mate_white=None,
                win_pct_white=50.0,
                pv_uci=[],
            )
        ],
        is_terminal=True,
        terminal_winner="draw",
        termination=term_str,
        legal_moves_count=legal_count,
        repetition_count=rep_count,
        claimable_draw=claimable,
    )


class StockfishPool:
    def __init__(
        self,
        stockfish_path: Optional[Path] = None,
        pool_size: Optional[int] = None,
        hash_mb: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self._path = stockfish_path or settings.resolve_stockfish_path()
        self._pool_size = max(1, pool_size or settings.ENGINE_POOL_SIZE)
        self._hash_mb = hash_mb or settings.ENGINE_HASH_MB
        self._queue: asyncio.Queue[chess.engine.SimpleEngine] = asyncio.Queue()
        self._started = False
        self._start_lock = asyncio.Lock()

    def _spawn_engine_sync(self) -> chess.engine.SimpleEngine:
        engine = chess.engine.SimpleEngine.popen_uci(str(self._path))
        try:
            engine.configure({"Threads": 1, "Hash": self._hash_mb})
        except Exception as exc:
            logger.warning("Stockfish configure warning: %s", exc)
        return engine

    async def start(self) -> None:
        async with self._start_lock:
            if self._started:
                return
            logger.info(
                "Starting StockfishPool (%d workers) from %s", self._pool_size, self._path
            )
            engines = await asyncio.gather(
                *[asyncio.to_thread(self._spawn_engine_sync) for _ in range(self._pool_size)]
            )
            for eng in engines:
                await self._queue.put(eng)
            self._started = True

    async def close(self) -> None:
        async with self._start_lock:
            if not self._started:
                return
            while not self._queue.empty():
                eng = self._queue.get_nowait()
                try:
                    await asyncio.to_thread(eng.quit)
                except Exception:
                    pass
            self._started = False

    def _analyze_sync(
        self,
        engine: chess.engine.SimpleEngine,
        board: chess.Board,
        depth: int,
        multipv: int,
        movetime_ms: int,
        *,
        has_history: bool = False,
    ) -> PositionEval:
        legal_count = board.legal_moves.count()
        effective_multipv = max(1, min(multipv, legal_count))
        limit = chess.engine.Limit(depth=depth, time=movetime_ms / 1000.0)
        raw_infos = engine.analyse(board, limit, multipv=effective_multipv)
        if not isinstance(raw_infos, list):
            raw_infos = [raw_infos]

        lines: list[EngineLine] = []
        for idx, info in enumerate(raw_infos, start=1):
            pov_score = info.get("score")
            cp_white: Optional[int] = 0
            mate_white: Optional[int] = None
            if pov_score is not None:
                white_score = pov_score.white()
                if white_score.is_mate():
                    mate_white = white_score.mate()
                    cp_white = None
                else:
                    cp_white = white_score.score(mate_score=10000)

            pv_moves = info.get("pv") or []
            pv_uci = [m.uci() for m in pv_moves[:10]]
            win_white = cp_to_win_pct_white(cp_white, mate_white)
            lines.append(
                EngineLine(
                    multipv=info.get("multipv", idx),
                    cp_white=cp_white,
                    mate_white=mate_white,
                    win_pct_white=win_white,
                    pv_uci=pv_uci,
                )
            )

        lines.sort(key=lambda x: x.multipv)
        return PositionEval(
            fen=board.fen(),
            lines=lines,
            legal_moves_count=legal_count,
            repetition_count=count_position_repetitions(board) if has_history else None,
            claimable_draw=_detect_claimable_draw(board, has_history=has_history),
        )

    async def analyze_board(
        self,
        board: chess.Board,
        *,
        has_history: bool = False,
        depth: Optional[int] = None,
        multipv: Optional[int] = None,
        movetime_ms: Optional[int] = None,
    ) -> PositionEval:
        validate_chess_board(board, "盘面")
        terminal = _evaluate_terminal(board, has_history=has_history)
        if terminal is not None:
            return terminal

        if not self._started:
            await self.start()

        settings = get_settings()
        use_depth = depth or settings.ENGINE_DEPTH
        use_multipv = multipv or settings.ENGINE_MULTIPV
        use_movetime = movetime_ms or settings.ENGINE_MOVETIME_MS

        # 传给 Stockfish 进程前复制保留历史栈（供重复局面评估），避免并发线程竞态
        board_copy = board.copy(stack=has_history)
        engine = await self._queue.get()
        try:
            return await asyncio.to_thread(
                self._analyze_sync,
                engine,
                board_copy,
                use_depth,
                use_multipv,
                use_movetime,
                has_history=has_history,
            )
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError) as exc:
            logger.error("Stockfish worker crashed (%s), respawning...", exc)
            try:
                await asyncio.to_thread(engine.quit)
            except Exception:
                pass
            engine = await asyncio.to_thread(self._spawn_engine_sync)
            return await asyncio.to_thread(
                self._analyze_sync,
                engine,
                board_copy,
                use_depth,
                use_multipv,
                use_movetime,
                has_history=has_history,
            )
        finally:
            await self._queue.put(engine)

    async def analyze_fen(
        self,
        fen: str,
        *,
        depth: Optional[int] = None,
        multipv: Optional[int] = None,
        movetime_ms: Optional[int] = None,
    ) -> PositionEval:
        board = chess.Board(fen)
        return await self.analyze_board(
            board,
            has_history=False,
            depth=depth,
            multipv=multipv,
            movetime_ms=movetime_ms,
        )

    async def analyze_batch(
        self,
        items: list[tuple[int, str, bool]],
    ) -> dict[int, PositionEval]:
        """
        并发评估一批盘面：items 为 (ply_idx, fen, is_book_pos) 列表。
        开局理论盘面自动使用更轻快的 ENGINE_BOOK_DEPTH + MultiPV=2 以极大加速首屏秒开。
        """
        settings = get_settings()

        async def _eval_one(ply_idx: int, fen: str, is_book: bool) -> tuple[int, PositionEval]:
            ev = await self.analyze_fen(
                fen,
                depth=settings.ENGINE_BOOK_DEPTH if is_book else settings.ENGINE_DEPTH,
                multipv=2 if is_book else settings.ENGINE_MULTIPV,
                movetime_ms=140 if is_book else settings.ENGINE_MOVETIME_MS,
            )
            return ply_idx, ev

        results = await asyncio.gather(*[_eval_one(p, f, b) for p, f, b in items])
        return dict(results)

    async def analyze_board_batch(
        self,
        items: list[tuple[int, chess.Board, bool]],
        *,
        has_history: bool = True,
    ) -> dict[int, PositionEval]:
        """并发评估一批带完整走法栈的棋盘对象（保留重复局面与自动和棋历史）。"""
        settings = get_settings()

        async def _eval_one(
            ply_idx: int, board: chess.Board, is_book: bool
        ) -> tuple[int, PositionEval]:
            ev = await self.analyze_board(
                board,
                has_history=has_history,
                depth=settings.ENGINE_BOOK_DEPTH if is_book else settings.ENGINE_DEPTH,
                multipv=2 if is_book else settings.ENGINE_MULTIPV,
                movetime_ms=140 if is_book else settings.ENGINE_MOVETIME_MS,
            )
            return ply_idx, ev

        results = await asyncio.gather(*[_eval_one(p, b, bk) for p, b, bk in items])
        return dict(results)


_global_pool: Optional[StockfishPool] = None


def get_stockfish_pool() -> StockfishPool:
    global _global_pool
    if _global_pool is None:
        _global_pool = StockfishPool()
    return _global_pool
