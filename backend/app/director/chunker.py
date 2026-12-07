"""自适应软边界分段切块器与跨段确定性局势摘要头构建。"""
from __future__ import annotations

from typing import Optional

import chess

from app.engine.win_model import PositionEval
from app.schemas.game import GameHeaders
from app.schemas.move_fact import MoveCategory, MoveFact
from app.symbolic.board_diff import material_balance_cp


def build_chunks(
    facts: list[MoveFact],
    *,
    first_chunk_size: int = 12,
    normal_chunk_size: int = 14,
) -> list[tuple[int, int]]:
    """
    将全盘 MoveFact 切分为 1-indexed 闭区间 (start_ply, end_ply) 列表：
    - Chunk 0 固定轻量化（12 半回合），确保导入后极速出首包
    - 后续分段 14 半回合，并在连续同格吃子交换中自动顺延 +1~2 半回合避免截断兑子序列
    """
    total = len(facts)
    if total == 0:
        return []

    fact_by_ply = {f.ply: f for f in facts}
    chunks: list[tuple[int, int]] = []
    start = 1

    while start <= total:
        target = first_chunk_size if not chunks else normal_chunk_size
        end = min(total, start + target - 1)

        # 软边界防截断：如果 end 是吃子且下一步在同一格反吃，顺延最多 2 个半回合
        ext = 0
        while end < total and ext < 2:
            cur = fact_by_ply[end]
            nxt = fact_by_ply[end + 1]
            is_cap_cur = "x" in cur.san
            is_recap_same_sq = ("x" in nxt.san) and (nxt.uci[2:4] == cur.uci[2:4])
            if is_cap_cur and is_recap_same_sq:
                end += 1
                ext += 1
            else:
                break

        # 避免末尾留下 <= 4 半回合的孤立碎片段，并入当前段
        if total - end <= 4 and end < total:
            end = total

        chunks.append((start, end))
        start = end + 1

    return chunks


def build_symbolic_context_header(
    prior_facts: list[MoveFact],
    headers: GameHeaders,
    *,
    initial_board: Optional[chess.Board] = None,
    initial_eval: Optional[PositionEval] = None,
) -> dict[str, object]:
    """
    为乱序插队生成的分段（或与前序 chunk_summary 共同使用）生成 100% 确定性的前情提要。
    支持自定义 SetUp FEN：从真实起始盘面与初始评估计算子力差与胜率，不再写死标准起始局面。
    """
    if not prior_facts:
        is_standard_start = (
            initial_board is None
            or initial_board.fen().split(" ")[0] == chess.STARTING_BOARD_FEN
        )
        mat_white = (
            material_balance_cp(initial_board, chess.WHITE)
            if initial_board is not None
            else 0
        )
        win_white = (
            initial_eval.win_pct_white
            if initial_eval is not None
            else 50.0
        )
        default_opening = "标准起始局面" if is_standard_start else "自定义起始局面"
        ctx: dict[str, object] = {
            "opening": headers.opening_name_zh or headers.opening_name_en or default_opening,
            "eco": headers.eco or "",
            "prior_highlights": [],
            "current_material_diff_white_cp": mat_white,
            "current_win_pct_white": win_white,
        }
        if initial_board is not None and not is_standard_start:
            ctx["starting_fullmove_number"] = initial_board.fullmove_number
            ctx["starting_turn"] = "white" if initial_board.turn == chess.WHITE else "black"
        return ctx

    last = prior_facts[-1]
    board = chess.Board(last.fen_after)
    mat_white = material_balance_cp(board, chess.WHITE)

    highlights: list[str] = []
    for f in prior_facts:
        if f.category in (
            MoveCategory.BLUNDER,
            MoveCategory.MISTAKE,
            MoveCategory.BRILLIANT,
            MoveCategory.GREAT,
        ):
            mv_str = f"{f.move_number}.{f.san}" if f.mover == "white" else f"{f.move_number}...{f.san}"
            highlights.append(f"{mv_str}({f.category.value}, Δ={f.mover_win_delta:+.1f}%)")

    return {
        "opening": headers.opening_name_zh or headers.opening_name_en or "未知开局",
        "eco": headers.eco or "",
        "game_phase": last.game_phase.value,
        "current_material_diff_white_cp": mat_white,
        "current_win_pct_white": last.win_pct_white_after,
        "prior_highlights": highlights[-5:],
    }
