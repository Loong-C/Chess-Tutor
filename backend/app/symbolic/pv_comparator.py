"""
实战惩罚分支 vs 引擎最佳分支对比摘要器（PV Comparator）：
- 严格从 chess.Outcome.winner 计算终局胜负方向，绝不因分支极性把被将死写成“将死对手”；
- 展示步数精简为 5 半回合，但子力结算继续向后跨过明显反吃（如第 6 半回合 Bxd6），并区分锚点差与含实战总差；
- 精确追踪易位权丧失的真实起因（排除正常易位 O-O/O-O-O）并验证真实攻王证据（排除裸王误报）；
- 所有分支箭头均携带 branch_id + anchor + ply_offset，杜绝未来盘面空格箭头泄漏到 Beat 0。
"""
from __future__ import annotations

from typing import Literal, Optional

import chess

from app.schemas.move_fact import (
    ArrowBrush,
    CandidateArrow,
    TacticalFact,
    TacticalMotifType,
    VariationBranch,
)
from app.symbolic.board_diff import (
    SIDE_ZH,
    best_capture_on_square,
    material_balance_cp,
    sq_name,
)
from app.symbolic.tactics_detector import detect_move_tactics

TERMINATION_ZH: dict[str, str] = {
    "checkmate": "将死",
    "stalemate": "逼和",
    "insufficient_material": "子力不足自动判和",
    "fivefold_repetition": "五次重复自动判和",
    "seventyfive_moves": "七十五步规则自动判和",
    "threefold_repetition": "三次重复可申请和棋",
    "fifty_moves": "五十步规则可申请和棋",
}


def termination_to_str(term: chess.Termination) -> str:
    return term.name.lower()


def winner_to_str(winner: Optional[chess.Color]) -> Literal["white", "black", "draw"]:
    if winner is chess.WHITE:
        return "white"
    if winner is chess.BLACK:
        return "black"
    return "draw"


def rollout_pv(
    start_board: chess.Board,
    pv_uci: list[str],
    max_plies: int = 10,
) -> tuple[list[str], list[str], list[chess.Board]]:
    """逐步推演主变，返回 (moves_uci, moves_san, boards[0..k])。"""
    b = start_board.copy(stack=True)
    valid_uci: list[str] = []
    valid_san: list[str] = []
    boards: list[chess.Board] = [b.copy(stack=True)]
    for uci_str in pv_uci[:max_plies]:
        if b.is_game_over(claim_draw=False):
            break
        try:
            mv = chess.Move.from_uci(uci_str)
        except ValueError:
            break
        if not bool(mv) or mv == chess.Move.null() or mv not in b.legal_moves:
            break
        valid_san.append(b.san(mv))
        valid_uci.append(uci_str)
        b.push(mv)
        boards.append(b.copy(stack=True))
    return valid_uci, valid_san, boards


def _find_settlement_index(
    all_uci: list[str],
    all_boards: list[chess.Board],
    display_len: int,
) -> tuple[int, bool]:
    """
    从展示截断点 display_len 继续沿已获得的 PV 向前检查明显反吃/连续交换，
    返回 (settle_idx, is_material_settled)。
    """
    settle_idx = display_len
    # 若展示截断点恰好落在吃子或将军中途，继续延伸最多 4 个半回合跨过反吃（如歌剧院 3...Bg4 第 6 手 Bxd6）
    while settle_idx < len(all_uci) and settle_idx < display_len + 4:
        b_cur = all_boards[settle_idx]
        mv_nxt = chess.Move.from_uci(all_uci[settle_idx])
        if b_cur.is_capture(mv_nxt) or b_cur.is_check():
            settle_idx += 1
        else:
            break

    # 判断最终截面是否仍停在未完成的明显反吃上
    is_settled = True
    if settle_idx > 0:
        last_mv = chess.Move.from_uci(all_uci[settle_idx - 1])
        end_board = all_boards[settle_idx]
        if not end_board.is_game_over(claim_draw=False):
            recap_see, _ = best_capture_on_square(end_board, last_mv.to_square, end_board.turn)
            if recap_see >= 150:
                is_settled = False

    return settle_idx, is_settled


def _king_castling_mask(color: chess.Color) -> int:
    return (
        int(chess.BB_H1 | chess.BB_A1)
        if color == chess.WHITE
        else int(chess.BB_H8 | chess.BB_A8)
    )


def _analyze_king_exposure_along_pv(
    boards: list[chess.Board],
    moves_uci: list[str],
    victim_color: chess.Color,
) -> tuple[bool, str, bool, int]:
    """
    沿 PV 逐步追踪易位权丧失起因与攻王证据：
    返回 (king_exposed, king_note, forced_lost_castling, opp_checks_count)。
    - 严格排除己方主动完成的正常王车易位（O-O / O-O-O）；
    - 要求对手确实具备有效攻王棋子（排除裸王误报）。
    """
    if len(boards) < 2:
        return False, "", False, 0

    opp_color = not victim_color
    board_start = boards[0]
    board_end = boards[-1]
    king_start = board_start.king(victim_color)
    king_end = board_end.king(victim_color)
    if king_start is None or king_end is None:
        return False, "", False, 0

    mask = _king_castling_mask(victim_color)
    completed_castling = False
    evaded_with_king = False
    forced_lost_castling = False
    opp_checks_count = 0

    for idx, uci_str in enumerate(moves_uci):
        b_cur = boards[idx]
        b_nxt = boards[idx + 1]
        mv = chess.Move.from_uci(uci_str)
        if b_cur.turn == victim_color and b_cur.is_check() and mv.from_square == b_cur.king(victim_color):
            evaded_with_king = True
        if b_cur.turn == victim_color and b_cur.is_castling(mv):
            completed_castling = True
        if b_cur.turn == opp_color and b_nxt.is_check():
            opp_checks_count += 1

        had_before = bool(b_cur.castling_rights & mask)
        has_after = bool(b_nxt.castling_rights & mask)
        if had_before and not has_after and (b_cur.turn == opp_color or b_cur.is_check()):
            forced_lost_castling = True

    # 对手必须有非王攻击棋子才可能构成真实攻王威胁
    opp_attacking_pieces = sum(
        len(board_end.pieces(pt, opp_color))
        for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
    )
    if opp_attacking_pieces == 0:
        return False, "", forced_lost_castling, opp_checks_count

    back_rank = 0 if victim_color == chess.WHITE else 7
    dragged_out = (
        chess.square_rank(king_start) == back_rank
        and chess.square_rank(king_end) != back_rank
        and evaded_with_king
        and not completed_castling
    )
    deep_exposed = chess.square_rank(king_end) in (2, 3, 4, 5)

    if dragged_out and (forced_lost_castling or deep_exposed):
        return (
            True,
            f"{SIDE_ZH[victim_color]}的王在应将后移到 {sq_name(king_end)}" + (" 并失去易位权" if forced_lost_castling else ""),
            forced_lost_castling,
            opp_checks_count,
        )
    if forced_lost_castling and (opp_checks_count > 0 or dragged_out):
        return (
            True,
            f"迫使{SIDE_ZH[victim_color]}失去王车易位权、王城安全受损",
            forced_lost_castling,
            opp_checks_count,
        )
    return False, "", forced_lost_castling, opp_checks_count


def _has_king_attack_compensation(
    board_end: chess.Board,
    victim_color: chess.Color,
    *,
    king_exposed: bool,
    opp_checks_count: int,
) -> bool:
    """验证对手是否真的具备攻王补偿（非裸王、有攻击子力与将军/王城压力证据）。"""
    opp_color = not victim_color
    opp_major_minor = sum(
        len(board_end.pieces(pt, opp_color))
        for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
    )
    if opp_major_minor == 0:
        return False
    if king_exposed or opp_checks_count > 0:
        return True
    victim_king = board_end.king(victim_color)
    if victim_king is None:
        return False
    ring_attackers: set[chess.Square] = set()
    for ring_sq in chess.SquareSet(chess.BB_KING_ATTACKS[victim_king]) | chess.SquareSet([victim_king]):
        ring_attackers.update(board_end.attackers(opp_color, ring_sq))
    return len(ring_attackers) >= 2


def _format_terminal_outcome(
    outcome: chess.Outcome,
    mover_color: chess.Color,
) -> tuple[str, str, Literal["white", "black", "draw"]]:
    term_str = termination_to_str(outcome.termination)
    win_str = winner_to_str(outcome.winner)
    if outcome.termination == chess.Termination.CHECKMATE:
        if outcome.winner == mover_color:
            return f"最终{SIDE_ZH[mover_color]}将强行将死对手", term_str, win_str
        return f"最终{SIDE_ZH[mover_color]}将被对手将死", term_str, win_str
    zh = TERMINATION_ZH.get(term_str, "和棋")
    return f"最终将以{zh}收场", term_str, win_str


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
    - 错误步：punishment_line (anchor="after_move") + best_line (anchor="before_move")
    - 妙手/唯一解步：continuation_line (anchor="after_move")
    """
    mover_color = board_before.turn
    branches: list[VariationBranch] = []
    extra_tactics: list[TacticalFact] = []
    extra_arrows: list[CandidateArrow] = []

    base_material = material_balance_cp(board_before, mover_color)
    after_material = material_balance_cp(board_after, mover_color)

    played_branch_outcome: Optional[chess.Outcome] = None
    played_branch_mate_plies: Optional[int] = None

    # 1. 实战后续主变（错误步 -> 惩罚分支；正向步 -> 后续收益/演变主变）
    if post_pv_uci:
        all_p_uci, all_p_san, all_p_boards = rollout_pv(board_after, post_pv_uci, max_plies=10)
        if all_p_uci:
            display_len = len(all_p_uci) if all_p_boards[-1].is_game_over() else min(len(all_p_uci), 5)
            p_uci = all_p_uci[:display_len]
            p_san = all_p_san[:display_len]
            p_boards = all_p_boards[: display_len + 1]
            p_end = p_boards[-1]

            settle_idx, is_settled = _find_settlement_index(all_p_uci, all_p_boards, display_len)
            settle_board = all_p_boards[settle_idx]
            mat_after_settle = material_balance_cp(settle_board, mover_color)
            mat_diff_total = mat_after_settle - base_material
            mat_diff_anchor = mat_after_settle - after_material

            # 终局结果严格以真实棋盘 outcome() 为准（优先检查展示末端，再查结算末端）
            end_outcome = p_end.outcome(claim_draw=False)
            played_branch_outcome = end_outcome
            if end_outcome is not None and end_outcome.termination == chess.Termination.CHECKMATE:
                played_branch_mate_plies = len(p_uci) if p_end.is_checkmate() else settle_idx

            end_term: Optional[str] = None
            end_winner: Optional[Literal["white", "black", "draw"]] = None
            branch_id: Literal["punishment_line", "continuation_line"] = (
                "continuation_line" if is_positive_critical else "punishment_line"
            )

            if not is_positive_critical:
                first_reply = chess.Move.from_uci(p_uci[0])
                extra_arrows.append(
                    CandidateArrow(
                        id="PV_PUNISH",
                        orig=sq_name(first_reply.from_square),
                        dest=sq_name(first_reply.to_square),
                        brush=ArrowBrush.THREAT_RED,
                        reason=f"对手最强反击 {p_san[0]}",
                        branch_id="punishment_line",
                        anchor="after_move",
                        ply_offset=0,
                        relation="pv_punish",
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
                    # 未来盘面的战术箭头标记准确 ply_offset = step_idx + 1（绝不混入 Beat 0 的 ply_offset=0！）
                    for arr in step_arrows[:2]:
                        brush = ArrowBrush.THREAT_RED if step_idx == 0 else ArrowBrush.WARN_AMBER
                        extra_arrows.append(
                            arr.model_copy(
                                update={
                                    "brush": brush,
                                    "branch_id": "punishment_line",
                                    "anchor": "after_move",
                                    "ply_offset": step_idx + 1,
                                }
                            )
                        )

                    if b_s_after.is_checkmate():
                        opp_king = b_s_after.king(mover_color)
                        chk_sqs = [sq_name(c) for c in sorted(list(b_s_after.checkers()))]
                        extra_tactics.append(
                            TacticalFact(
                                motif=TacticalMotifType.MATE_THREAT,
                                side="opponent",
                                triggered_in="punishment_pv",
                                actor_square=chk_sqs[0] if chk_sqs else sq_name(mv_step.to_square),
                                actor_squares=chk_sqs,
                                target_squares=[sq_name(opp_king)] if opp_king is not None else [],
                                fact_summary=f"惩罚变化第 {step_idx + 1} 步对手走出 {p_san[step_idx]} 直接将死",
                            )
                        )

                king_exposed, king_note, _, opp_checks = _analyze_king_exposure_along_pv(
                    p_boards, p_uci, mover_color
                )
                if king_exposed:
                    end_king = p_end.king(mover_color)
                    extra_tactics.append(
                        TacticalFact(
                            motif=TacticalMotifType.KING_EXPOSURE,
                            side="opponent",
                            triggered_in="punishment_pv",
                            target_squares=[sq_name(end_king)] if end_king is not None else [],
                            fact_summary=f"惩罚变化中，{king_note}",
                        )
                    )

                if end_outcome is not None:
                    outcome_text, end_term, end_winner = _format_terminal_outcome(
                        end_outcome, mover_color
                    )
                elif mat_diff_total <= -150 and is_settled:
                    outcome_text = f"{SIDE_ZH[mover_color]}将在后续净亏约 {abs(mat_diff_total) / 100:.1f} 个兵当量的子力"
                elif mat_diff_total <= -150 and not is_settled:
                    outcome_text = "主变截断时仍有回吃，子力交换尚未落定"
                elif mat_diff_total > 0 and _has_king_attack_compensation(
                    settle_board,
                    mover_color,
                    king_exposed=king_exposed,
                    opp_checks_count=opp_checks,
                ):
                    expose_clause = f"（{king_note}）" if king_note else "（借强力先手直指国王与弱点）"
                    outcome_text = (
                        f"这段变化中{SIDE_ZH[mover_color]}的账面子力有所增加，对手仍有攻王机会{expose_clause}"
                    )
                elif king_exposed:
                    outcome_text = king_note
                else:
                    outcome_text = f"对手的首选应对是 {p_san[0]}"
            else:
                # 正向/稳健步的后续主变：同样严格根据 outcome.winner 判胜负（绝不把被对手将死写成将死对手！）
                if end_outcome is not None:
                    outcome_text, end_term, end_winner = _format_terminal_outcome(
                        end_outcome, mover_color
                    )
                elif mat_diff_total >= 150 and is_settled:
                    outcome_text = f"{SIDE_ZH[mover_color]}将在后续净赚约 {mat_diff_total / 100:.1f} 个兵当量的子力优势"
                elif mat_diff_total <= -150 and is_settled:
                    outcome_text = f"这段变化中{SIDE_ZH[mover_color]}的净子力减少约 {abs(mat_diff_total) / 100:.1f} 个兵当量"
                else:
                    outcome_text = f"{SIDE_ZH[mover_color]}保持着清晰的行棋节奏与应对计划"

            branches.append(
                VariationBranch(
                    branch_id=branch_id,
                    anchor="after_move",
                    anchor_fen=board_after.fen(),
                    moves_uci=p_uci,
                    moves_san=p_san,
                    end_fen=p_end.fen(),
                    material_diff_mover_cp=mat_diff_total,
                    material_diff_from_anchor_cp=mat_diff_anchor,
                    is_material_settled=is_settled,
                    end_termination=end_term,
                    end_winner=end_winner,
                    summary=f"若按实战继续 {' '.join(p_san)}，{outcome_text}",
                )
            )

    # 2. 最佳替代走法主变（仅当实战未走引擎首选时构建 best_line，anchor="before_move"）
    if pre_pv_uci and pre_pv_uci[0] != played_move.uci():
        all_b_uci, all_b_san, all_b_boards = rollout_pv(board_before, pre_pv_uci, max_plies=10)
        if all_b_uci:
            b_display_len = len(all_b_uci) if all_b_boards[-1].is_game_over() else min(len(all_b_uci), 5)
            b_uci = all_b_uci[:b_display_len]
            b_san = all_b_san[:b_display_len]
            b_boards = all_b_boards[: b_display_len + 1]
            b_end = b_boards[-1]

            b_settle_idx, b_is_settled = _find_settlement_index(
                all_b_uci, all_b_boards, b_display_len
            )
            b_settle_board = all_b_boards[b_settle_idx]
            mat_best = material_balance_cp(b_settle_board, mover_color)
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
                    branch_id="best_line",
                    anchor="before_move",
                    ply_offset=0,
                    relation="pv_best",
                )
            )

            b_outcome = b_end.outcome(claim_draw=False)
            b_end_term: Optional[str] = None
            b_end_winner: Optional[Literal["white", "black", "draw"]] = None
            if b_outcome is not None:
                b_end_term = termination_to_str(b_outcome.termination)
                b_end_winner = winner_to_str(b_outcome.winner)
                if b_outcome.termination == chess.Termination.CHECKMATE:
                    if b_outcome.winner == mover_color:
                        best_summary = (
                            f"退回一步改走 {b_san[0]}（参考续着 {' '.join(b_san)}）可直接强行将死对手"
                        )
                    else:
                        b_mate_plies = len(b_uci) if b_end.is_checkmate() else b_settle_idx
                        # played_branch 从 after_move 起算，比 before_move 起算的 best_line 少计实战首步（+1）
                        if (
                            played_branch_outcome is not None
                            and played_branch_outcome.termination == chess.Termination.CHECKMATE
                            and played_branch_outcome.winner != mover_color
                            and played_branch_mate_plies is not None
                            and b_mate_plies > played_branch_mate_plies + 1
                        ):
                            best_summary = (
                                f"退回一步改走 {b_san[0]}（参考续着 {' '.join(b_san)}）虽仍处败势，但能多拖延防守回合"
                            )
                        else:
                            best_summary = (
                                f"退回一步改走 {b_san[0]}（参考续着 {' '.join(b_san)}）同样难逃被对手将死的败局"
                            )
                else:
                    zh = TERMINATION_ZH.get(b_end_term, "和棋")
                    best_summary = f"退回一步改走 {b_san[0]}（参考续着 {' '.join(b_san)}）可引导至{zh}"
            else:
                best_summary = (
                    f"退回一步改走 {b_san[0]}（参考续着 {' '.join(b_san)}）是走前引擎首选"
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
                    material_diff_from_anchor_cp=mat_diff_best,
                    is_material_settled=b_is_settled,
                    end_termination=b_end_term,
                    end_winner=b_end_winner,
                    summary=best_summary,
                )
            )

    return branches, extra_tactics, extra_arrows
