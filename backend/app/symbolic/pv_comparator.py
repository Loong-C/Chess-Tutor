"""
实战惩罚分支 vs 引擎最佳分支对比摘要器（PV Comparator）：
- 对惩罚主变执行多步扫描（step 0, 2, 4），精准捕捉如煎肝攻击 6. Nxf7 Kxf7 7. Qf3+ Ke6 中的后续击双、牵制与国王暴露；
- 严格保证惩罚摘要的极性一致性：即使对手通过弃子攻王导致己方账面暂时多子，绝不输出“己方净赚子力优势”的自相矛盾描述。
"""
from __future__ import annotations

from typing import Literal

import chess

from app.schemas.move_fact import (
    ArrowBrush,
    CandidateArrow,
    TacticalFact,
    TacticalMotifType,
    VariationBranch,
)
from app.symbolic.board_diff import SIDE_ZH, material_balance_cp, sq_name
from app.symbolic.tactics_detector import detect_move_tactics


def _rollout_pv(
    start_board: chess.Board,
    pv_uci: list[str],
    max_plies: int = 5,
) -> tuple[list[str], list[str], list[chess.Board]]:
    """逐步推演主变，返回 (moves_uci, moves_san, boards[0..k])。"""
    b = start_board.copy(stack=False)
    valid_uci: list[str] = []
    valid_san: list[str] = []
    boards: list[chess.Board] = [b.copy(stack=False)]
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
        boards.append(b.copy(stack=False))
    return valid_uci, valid_san, boards


def _king_castling_mask(color: chess.Color) -> int:
    return (
        int(chess.BB_H1 | chess.BB_A1)
        if color == chess.WHITE
        else int(chess.BB_H8 | chess.BB_A8)
    )


def _detect_punishment_king_exposure(
    board_start: chess.Board,
    board_end: chess.Board,
    victim_color: chess.Color,
) -> tuple[bool, str]:
    """检测惩罚支线中己方王是否被拖出底线暴露在危险区域（并丧失王车易位权）。"""
    king_start = board_start.king(victim_color)
    king_end = board_end.king(victim_color)
    if king_start is None or king_end is None:
        return False, ""

    back_rank = 0 if victim_color == chess.WHITE else 7
    had_castling = bool(board_start.castling_rights & _king_castling_mask(victim_color))
    lost_castling = had_castling and not bool(
        board_end.castling_rights & _king_castling_mask(victim_color)
    )
    dragged_out = (
        chess.square_rank(king_start) == back_rank
        and chess.square_rank(king_end) != back_rank
    )
    deep_exposed = chess.square_rank(king_end) in (2, 3, 4, 5)

    if dragged_out and (lost_castling or deep_exposed):
        return (
            True,
            f"把{SIDE_ZH[victim_color]}的王强行拖到暴露的 {sq_name(king_end)} 格并失去王车易位权",
        )
    if lost_castling:
        return True, f"迫使{SIDE_ZH[victim_color]}失去王车易位权、王城安全受损"
    return False, ""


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
    为关键转折步构建精确支线：
    - 错误步：punishment_line (anchor="after_move", 对手多步反击) + best_line (anchor="before_move", 推荐正解)
    - 妙手/唯一解步：continuation_line (anchor="after_move", 妙手后续收益演示)
    """
    mover_color = board_before.turn
    branches: list[VariationBranch] = []
    extra_tactics: list[TacticalFact] = []
    extra_arrows: list[CandidateArrow] = []

    base_material = material_balance_cp(board_before, mover_color)

    # 1. 实战后续主变（错误步 -> 惩罚分支；妙手/唯一解 -> 收益主变）
    if post_pv_uci:
        p_uci, p_san, p_boards = _rollout_pv(board_after, post_pv_uci, max_plies=5)
        if p_uci:
            p_end = p_boards[-1]
            mat_after_branch = material_balance_cp(p_end, mover_color)
            mat_diff = mat_after_branch - base_material

            if not is_positive_critical:
                # 扫描对手在惩罚主变中的连续关键手（step 0, 2, 4）
                first_reply = chess.Move.from_uci(p_uci[0])
                extra_arrows.append(
                    CandidateArrow(
                        id="PV_PUNISH",
                        orig=sq_name(first_reply.from_square),
                        dest=sq_name(first_reply.to_square),
                        brush=ArrowBrush.THREAT_RED,
                        reason=f"对手最强反击 {p_san[0]}",
                    )
                )

                for step_idx in range(0, len(p_uci), 2):
                    mv_step = chess.Move.from_uci(p_uci[step_idx])
                    b_s_before = p_boards[step_idx]
                    b_s_after = p_boards[step_idx + 1]
                    step_tactics, step_arrows = detect_move_tactics(
                        b_s_before,
                        mv_step,
                        b_s_after,
                        side_label="opponent",
                        triggered_in="punishment_pv",
                    )
                    for tac in step_tactics[:2]:
                        prefix = (
                            f"对手立即 {p_san[0]} 后，"
                            if step_idx == 0
                            else f"惩罚变化第 {step_idx + 1} 步对手 {p_san[step_idx]}："
                        )
                        extra_tactics.append(
                            tac.model_copy(update={"fact_summary": prefix + tac.fact_summary})
                        )
                    # 首步反击的战术箭头用 threatRed，后续步战术箭头用 warnAmber（避免满屏红色重叠）
                    for arr in step_arrows[:2]:
                        brush = ArrowBrush.THREAT_RED if step_idx == 0 else ArrowBrush.WARN_AMBER
                        extra_arrows.append(arr.model_copy(update={"brush": brush}))

                    # 若第 2 手之后对方反击产生将死
                    if b_s_after.is_checkmate():
                        opp_king = b_s_after.king(mover_color)
                        extra_tactics.append(
                            TacticalFact(
                                motif=TacticalMotifType.MATE_THREAT,
                                side="opponent",
                                triggered_in="punishment_pv",
                                actor_square=sq_name(mv_step.to_square),
                                target_squares=[sq_name(opp_king)] if opp_king is not None else [],
                                fact_summary=f"惩罚变化第 {step_idx + 1} 步对手走出 {p_san[step_idx]} 直接将死",
                            )
                        )

                # 检测弃子攻王 / 国王暴露
                king_exposed, king_note = _detect_punishment_king_exposure(
                    board_after, p_end, mover_color
                )
                if king_exposed:
                    end_king = p_end.king(mover_color)
                    extra_tactics.append(
                        TacticalFact(
                            motif=TacticalMotifType.MATE_THREAT,
                            side="opponent",
                            triggered_in="punishment_pv",
                            target_squares=[sq_name(end_king)] if end_king is not None else [],
                            fact_summary=f"惩罚变化中，对手强行{king_note}，随后连续借子力配合发起猛烈攻王",
                        )
                    )

                # === 极性一致性铁律：punishment_line 绝不允许输出“己方净赚子力优势” ===
                if p_end.is_checkmate():
                    outcome = "最终会被直接将死"
                elif mat_diff <= -150:
                    outcome = f"{SIDE_ZH[mover_color]}将在后续净亏约 {abs(mat_diff) / 100:.1f} 个兵当量的子力"
                elif mat_diff > 0:
                    expose_clause = f"（{king_note}）" if king_note else "（借强力先手直指国王与弱点）"
                    outcome = (
                        f"对手甚至不惜弃子强攻{expose_clause}，虽然{SIDE_ZH[mover_color]}账面暂时多子，"
                        f"但国王极度危险、局面已明显吃亏"
                    )
                elif king_exposed:
                    outcome = f"对手可{king_note}，{SIDE_ZH[mover_color]}陷入被动挨打"
                else:
                    outcome = f"对手借连贯反击抢占主动，{SIDE_ZH[mover_color]}防守将非常吃力"
            else:
                # 妙手 / 唯一解的正向收益主变
                if p_end.is_checkmate():
                    outcome = "最终将强行将死对手"
                elif mat_diff >= 150:
                    outcome = f"{SIDE_ZH[mover_color]}将在后续净赚约 {mat_diff / 100:.1f} 个兵当量的子力优势"
                else:
                    outcome = f"{SIDE_ZH[mover_color]}牢牢掌握进攻节奏与主动权"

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
        b_uci, b_san, b_boards = _rollout_pv(board_before, pre_pv_uci, max_plies=5)
        if b_uci:
            b_end = b_boards[-1]
            mat_best = material_balance_cp(b_end, mover_color)
            mat_diff_best = mat_best - base_material
            best_mv0 = chess.Move.from_uci(b_uci[0])

            best_tactics, _ = detect_move_tactics(
                board_before,
                best_mv0,
                b_boards[1],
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
                    summary=f"退回一步改走 {b_san[0]}（参考续着 {' '.join(b_san)}）可以稳住局面、化解威胁",
                )
            )

    return branches, extra_tactics, extra_arrows
