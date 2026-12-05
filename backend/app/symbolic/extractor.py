"""
语义提取层总入口（Stateless Atomic Extractor）：
analyze_transition() 既被整局 PGN 复盘流水线调用，
也直接作为远期“局面自由追问（如果这里走 h6 会怎样）”的原子能力接口。
"""
from __future__ import annotations

from typing import Literal, Optional

import chess

from app.engine.win_model import PositionEval, classify_move, detect_game_phase
from app.schemas.move_fact import (
    ArrowBrush,
    CandidateArrow,
    CommentaryTier,
    MoveCategory,
    MoveFact,
    OpeningInfo,
    TacticalFact,
    TacticalMotifType,
)
from app.symbolic.board_diff import sq_name
from app.symbolic.intent_tagger import tag_move_intents
from app.symbolic.pv_comparator import compare_critical_branches
from app.symbolic.salience_filter import filter_and_package
from app.symbolic.tactics_detector import (
    detect_back_rank_weakness,
    detect_move_tactics,
    detect_sacrifice_motif,
)


def _uci_to_san(board: chess.Board, uci_str: str) -> str:
    if not uci_str:
        return ""
    try:
        mv = chess.Move.from_uci(uci_str)
        if mv in board.legal_moves:
            return board.san(mv)
    except ValueError:
        pass
    return uci_str


def _derive_skill_tags(
    category: MoveCategory,
    intents: list,
    tactics: list,
    phase: str,
) -> list[str]:
    """为远期棋手能力雷达图预留结构化能力维度标签。"""
    tags: set[str] = {f"phase_{phase}"}
    if category in (MoveCategory.BLUNDER, MoveCategory.MISTAKE):
        tags.add("blunder_prevention")
    if category in (MoveCategory.BRILLIANT, MoveCategory.GREAT):
        tags.add("tactical_calculation")
    for tac in tactics:
        tags.add(f"tactic_{tac.motif.value}")
    for ins in intents:
        tags.add(f"intent_{ins.intent.value}")
    return sorted(tags)


def analyze_transition(
    *,
    ply: int,
    board_before: chess.Board,
    move: chess.Move,
    eval_before: PositionEval,
    eval_after: PositionEval,
    opening: Optional[OpeningInfo] = None,
) -> MoveFact:
    """
    无状态单步语义提取：结合走前/走后盘面与引擎 MultiPV，生成结构化 MoveFact。
    """
    mover_color = board_before.turn
    mover_str: Literal["white", "black"] = "white" if mover_color == chess.WHITE else "black"
    move_number = (ply + 1) // 2
    san = board_before.san(move)
    uci = move.uci()

    board_after = board_before.copy(stack=False)
    board_after.push(move)

    pre_pv_uci = eval_before.best_line.pv_uci if eval_before.lines else []
    post_pv_uci = eval_after.best_line.pv_uci if eval_after.lines else []

    # 1. 检测弃子特征（供妙手 !! 判定）及预判对手惩罚首步是否有战术
    is_sacrifice = detect_sacrifice_motif(board_before, move, board_after, post_pv_uci)
    has_sharp_punishment = False
    if post_pv_uci:
        try:
            r0 = chess.Move.from_uci(post_pv_uci[0])
            if r0 in board_after.legal_moves:
                b_r0 = board_after.copy(stack=False)
                b_r0.push(r0)
                r0_tactics, _ = detect_move_tactics(
                    board_after,
                    r0,
                    b_r0,
                    side_label="opponent",
                    triggered_in="punishment_pv",
                )
                has_sharp_punishment = bool(r0_tactics) or b_r0.is_checkmate()
        except ValueError:
            pass

    # 2. 着法分类与解说层级判定
    category, tier, mover_win_delta, uniqueness_gap = classify_move(
        ply=ply,
        mover=mover_str,
        played_uci=uci,
        eval_before=eval_before,
        eval_after=eval_after,
        opening=opening,
        is_sacrifice=is_sacrifice,
        has_sharp_punishment_tactic=has_sharp_punishment,
    )

    is_error_move = category in (
        MoveCategory.BLUNDER,
        MoveCategory.MISTAKE,
        MoveCategory.INACCURACY,
    )
    is_positive_critical = category in (MoveCategory.BRILLIANT, MoveCategory.GREAT)
    phase = detect_game_phase(board_after, ply, in_book=(category == MoveCategory.BOOK))

    # 3. 提取实战盘面战术模式（若已直接将死则优先记录终局将死事实，避免无意义捉双噪声）
    if board_after.is_checkmate():
        opp_king = board_after.king(not mover_color)
        tactics = [
            TacticalFact(
                motif=TacticalMotifType.MATE_THREAT,
                side="mover",
                triggered_in="played_board",
                actor_square=sq_name(move.to_square),
                target_squares=[sq_name(opp_king)] if opp_king is not None else [],
                fact_summary=f"走出致命将死着法 {san}，彻底封死敌王所有逃生路线，赢得胜利",
            )
        ]
        raw_arrows = [
            CandidateArrow(
                id="MATE",
                orig=sq_name(move.to_square),
                dest=sq_name(opp_king) if opp_king is not None else sq_name(move.to_square),
                brush=ArrowBrush.BEST_GREEN,
                reason=f"{san} 终局将死",
            )
        ]
    else:
        tactics, raw_arrows = detect_move_tactics(
            board_before,
            move,
            board_after,
            side_label="mover",
            triggered_in="played_board",
            post_pv_uci=post_pv_uci,
            is_error_move=is_error_move,
        )

    # 额外检查强制杀棋威胁（如 16. Qb8+!! 逼迫 16...Nxb8 17. Rd8#）
    if (
        not board_after.is_checkmate()
        and eval_after.mate_white is not None
        and ((mover_color == chess.WHITE and 0 < eval_after.mate_white <= 3) or (mover_color == chess.BLACK and -3 <= eval_after.mate_white < 0))
    ):
        opp_king = board_after.king(not mover_color)
        mate_n = abs(eval_after.mate_white)
        tactics.insert(
            0,
            TacticalFact(
                motif=TacticalMotifType.MATE_THREAT,
                side="mover",
                triggered_in="played_board",
                actor_square=sq_name(move.to_square),
                target_squares=[sq_name(opp_king)] if opp_king is not None else [],
                fact_summary=f"走出 {san} 形成不可阻挡的 {mate_n} 步必杀攻势（将死倒计时）",
            ),
        )

    # 额外检查走子方底线弱点（仅在对手车/后具备杀机且非平静开局时）
    if is_error_move:
        back_rank = detect_back_rank_weakness(board_after, mover_color)
        if back_rank is not None:
            tactics.append(back_rank)

    # 4. 提取常规步具体意图（将死步无需补充琐碎意图；错误步视觉焦点优先留给惩罚与正解）
    if board_after.is_checkmate():
        intents, intent_arrows = [], []
    else:
        intents, intent_arrows = tag_move_intents(
            board_before,
            move,
            board_after,
            phase=phase,
            post_pv_uci=post_pv_uci,
        )
    if not is_error_move:
        # 常规步和妙手步将柔和意图箭头放入候选
        if is_positive_critical:
            raw_arrows.insert(
                0,
                CandidateArrow(
                    id="STAR_MV",
                    orig=sq_name(move.from_square),
                    dest=sq_name(move.to_square),
                    brush=ArrowBrush.BEST_GREEN,
                    reason=f"精彩关键着法 {san}",
                ),
            )
        raw_arrows.extend(intent_arrows)

    # 5. 关键步构建实战惩罚/收益分支与引擎最佳分支
    variations = []
    if tier == CommentaryTier.CRITICAL:
        variations, pv_tactics, pv_arrows = compare_critical_branches(
            board_before,
            move,
            board_after,
            pre_pv_uci=pre_pv_uci,
            post_pv_uci=post_pv_uci,
            is_positive_critical=is_positive_critical,
        )
        tactics.extend(pv_tactics)
        raw_arrows = pv_arrows + raw_arrows

    # 6. 显著性降噪与白名单封箱
    kept_intents, kept_tactics, kept_arrows, ref_squares = filter_and_package(
        tier=tier,
        from_sq=sq_name(move.from_square),
        to_sq=sq_name(move.to_square),
        intents=intents,
        tactics=tactics,
        variations=variations,
        raw_arrows=raw_arrows,
    )

    best_uci = eval_before.best_move_uci or uci
    best_san = _uci_to_san(board_before, best_uci)

    return MoveFact(
        ply=ply,
        move_number=move_number,
        mover=mover_str,
        san=san,
        uci=uci,
        fen_before=board_before.fen(),
        fen_after=board_after.fen(),
        game_phase=phase,
        eval_cp_white_before=eval_before.cp_white,
        eval_cp_white_after=eval_after.cp_white,
        mate_white_before=eval_before.mate_white,
        mate_white_after=eval_after.mate_white,
        win_pct_white_before=eval_before.win_pct_white,
        win_pct_white_after=eval_after.win_pct_white,
        mover_win_delta=mover_win_delta,
        uniqueness_gap_win_pct=uniqueness_gap,
        category=category,
        tier=tier,
        best_move_uci=best_uci,
        best_move_san=best_san,
        is_top_engine_choice=(uci == best_uci),
        opening=opening,
        intents=kept_intents,
        tactics=kept_tactics,
        variations=variations,
        candidate_arrows=kept_arrows,
        referenced_squares=ref_squares,
        skill_tags=_derive_skill_tags(category, kept_intents, kept_tactics, phase.value),
    )
