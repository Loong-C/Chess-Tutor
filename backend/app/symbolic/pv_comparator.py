"""实战惩罚分支 vs 引擎最佳分支对比摘要器（PV Comparator）。"""
from __future__ import annotations

from typing import Literal

import chess

from app.schemas.move_fact import (
    ArrowBrush,
    CandidateArrow,
    TacticalFact,
    VariationBranch,
)
from app.symbolic.board_diff import SIDE_ZH, material_balance_cp, sq_name
from app.symbolic.tactics_detector import detect_move_tactics


def _rollout_pv(
    start_board: chess.Board,
    pv_uci: list[str],
    max_plies: int = 5,
) -> tuple[list[str], list[str], chess.Board]:
    b = start_board.copy(stack=False)
    valid_uci: list[str] = []
    valid_san: list[str] = []
    for uci_str in pv_uci[:max_plies]:
        try:
            mv = chess.Move.from_uci(uci_str)
        except ValueError:
            break
        if mv not in b.legal_moves:
            break
        valid_san.append(b.san(mv))
        valid_uci.append(uci_str)
        b.push(mv)
    return valid_uci, valid_san, b


def compare_critical_branches(
    board_before: chess.Board,
    played_move: chess.Move,
    board_after: chess.Board,
    *,
    pre_pv_uci: list[str],
    post_pv_uci: list[str],
    is_positive_critical: bool = False,
) -> tuple[list[VariationBranch], list[TacticalFact], list[CandidateArrow]]:
    """
    为关键转折步构建两条精确支线：
    - 错误步：punishment_line (anchor="after_move", 对手反击) + best_line (anchor="before_move", 推荐正解)
    - 妙手/唯一解步：continuation_line (anchor="after_move", 妙手后续收益演示)
    同时对对手第一手反击执行战术检测，指出具体被什么战术惩罚。
    """
    mover_color = board_before.turn
    branches: list[VariationBranch] = []
    extra_tactics: list[TacticalFact] = []
    extra_arrows: list[CandidateArrow] = []

    base_material = material_balance_cp(board_before, mover_color)

    # 1. 实战后续主变（错误步 -> 惩罚分支；妙手/唯一解 -> 收益主变）
    if post_pv_uci:
        p_uci, p_san, p_end = _rollout_pv(board_after, post_pv_uci, max_plies=5)
        if p_uci:
            mat_after_branch = material_balance_cp(p_end, mover_color)
            mat_diff = mat_after_branch - base_material

            # 分析对手第 1 手反击的战术动作
            first_reply = chess.Move.from_uci(p_uci[0])
            b_after_reply = board_after.copy(stack=False)
            b_after_reply.push(first_reply)

            if not is_positive_critical:
                reply_tactics, reply_arrows = detect_move_tactics(
                    board_after,
                    first_reply,
                    b_after_reply,
                    side_label="opponent",
                    triggered_in="punishment_pv",
                )
                extra_tactics.extend(reply_tactics[:2])
                extra_arrows.extend(reply_arrows[:2])
                extra_arrows.append(
                    CandidateArrow(
                        id="PV_PUNISH",
                        orig=sq_name(first_reply.from_square),
                        dest=sq_name(first_reply.to_square),
                        brush=ArrowBrush.THREAT_RED,
                        reason=f"对手最强惩罚回应 {p_san[0]}",
                    )
                )

            if p_end.is_checkmate():
                outcome = "最终导致强行将死"
            elif mat_diff <= -200:
                outcome = f"{SIDE_ZH[mover_color]}将在后续损失约 {abs(mat_diff) / 100:.1f} 个兵当量以上的子力"
            elif mat_diff >= 200:
                outcome = f"{SIDE_ZH[mover_color]}在后续净赚约 {mat_diff / 100:.1f} 个兵当量的子力优势"
            else:
                outcome = "后续局面主导权明显倾斜"

            branch_id: Literal["punishment_line", "continuation_line"] = (
                "continuation_line" if is_positive_critical else "punishment_line"
            )
            branches.append(
                VariationBranch(
                    branch_id=branch_id,
                    anchor="after_move",
                    anchor_fen=board_after.fen(),
                    moves_uci=p_uci,
                    moves_san=p_san,
                    end_fen=p_end.fen(),
                    material_diff_mover_cp=mat_diff,
                    summary=f"若按实战继续 {' '.join(p_san)}，{outcome}",
                )
            )

    # 2. 最佳替代走法主变（仅当实战未走引擎首选时构建 best_line，anchor="before_move"）
    if pre_pv_uci and pre_pv_uci[0] != played_move.uci():
        b_uci, b_san, b_end = _rollout_pv(board_before, pre_pv_uci, max_plies=5)
        if b_uci:
            mat_best = material_balance_cp(b_end, mover_color)
            mat_diff_best = mat_best - base_material
            best_mv0 = chess.Move.from_uci(b_uci[0])
            b_after_best0 = board_before.copy(stack=False)
            b_after_best0.push(best_mv0)

            best_tactics, _ = detect_move_tactics(
                board_before,
                best_mv0,
                b_after_best0,
                side_label="mover",
                triggered_in="best_pv",
            )
            extra_tactics.extend(best_tactics[:1])
            extra_arrows.append(
                CandidateArrow(
                    id="PV_BEST",
                    orig=sq_name(best_mv0.from_square),
                    dest=sq_name(best_mv0.to_square),
                    brush=ArrowBrush.BEST_GREEN,
                    reason=f"引擎推荐最佳着法 {b_san[0]}",
                )
            )

            branches.append(
                VariationBranch(
                    branch_id="best_line",
                    anchor="before_move",
                    anchor_fen=board_before.fen(),
                    moves_uci=b_uci,
                    moves_san=b_san,
                    end_fen=b_end.fen(),
                    material_diff_mover_cp=mat_diff_best,
                    summary=f"退回一步改走 {b_san[0]}（参考续着 {' '.join(b_san)}）可稳固局面并保持健康态势",
                )
            )

    return branches, extra_tactics, extra_arrows
