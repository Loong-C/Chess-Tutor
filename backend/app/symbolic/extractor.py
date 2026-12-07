"""
语义提取层总入口（Stateless Atomic Extractor）：
analyze_transition() 既被整局 PGN 复盘流水线调用，
也直接作为“局面自由追问（如果这里走 h6 会怎样）”的原子能力接口。
"""
from __future__ import annotations

from dataclasses import replace
from typing import Literal, Optional

import chess

from app.engine.win_model import (
    PositionEval,
    classify_move,
    detect_game_phase,
    detect_mate_distance_change,
)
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
from app.symbolic.board_diff import castling_rook_move, sq_name
from app.symbolic.intent_tagger import tag_move_intents
from app.symbolic.pv_comparator import (
    TERMINATION_ZH,
    compare_critical_branches,
)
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
        if bool(mv) and mv != chess.Move.null() and mv in board.legal_moves:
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


def _build_terminal_draw_summary(
    termination: str,
    san: str,
    *,
    is_error_move: bool,
) -> str:
    if termination == "stalemate":
        if is_error_move:
            return f"这步 {san} 直接造成逼和（对手无合法着法可走但未被将军），走前的评估优势随之消失"
        return f"走出 {san} 造成逼和（对手无合法着法但未被将军），对局立即判和"
    if termination == "insufficient_material":
        if is_error_move:
            return f"这步 {san} 导致盘面剩余子力不足以将死对手，对局立即自动判和，走前的评估优势随之消失"
        return f"走出 {san} 后双方剩余子力均不足以将死对手，对局自动判和"
    zh = TERMINATION_ZH.get(termination, "自动和棋")
    if is_error_move:
        return f"这步 {san} 触发{zh}，未能将优势转化为胜局"
    return f"走出 {san} 后触发{zh}，对局结束"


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
    if board_before.is_game_over(claim_draw=False):
        raise ValueError("对局已经结束，不能继续行棋")
    if not bool(move) or move == chess.Move.null() or not board_before.is_legal(move):
        raise ValueError(f"analyze_transition 收到非法着法：{move.uci() if move else 'null'}")

    mover_color = board_before.turn
    mover_str: Literal["white", "black"] = "white" if mover_color == chess.WHITE else "black"
    # 使用棋盘真实回合号（兼容自定义 SetUp FEN，如第 42 回合开局片段）
    move_number = board_before.fullmove_number
    san = board_before.san(move)
    uci = move.uci()

    # 保留着法栈历史（若 board_before 含历史，则五次重复等自动终局可被准确识别）
    board_after = board_before.copy(stack=True)
    board_after.push(move)

    outcome_after = board_after.outcome(claim_draw=False)
    if eval_before.legal_moves_count is None:
        eval_before = replace(eval_before, legal_moves_count=board_before.legal_moves.count())
    if outcome_after is not None:
        eval_after = PositionEval.from_outcome(board_after, outcome_after, eval_after.repetition_count)
    termination_after = eval_after.termination
    winner_after = eval_after.terminal_winner
    legal_moves_count_after = (
        eval_after.legal_moves_count
        if eval_after.legal_moves_count is not None
        else board_after.legal_moves.count()
    )
    is_terminal_after = termination_after is not None or eval_after.is_terminal

    pre_pv_uci = list(eval_before.best_line.pv_uci) if eval_before.lines else []
    post_pv_uci = [] if is_terminal_after else (list(eval_after.best_line.pv_uci) if eval_after.lines else [])

    # 1. 检测弃子特征及预判对手惩罚前 3 半回合内是否有战术组合
    is_sacrifice = detect_sacrifice_motif(board_before, move, board_after, post_pv_uci)
    has_sharp_punishment = False
    if post_pv_uci:
        probe_b = board_after.copy(stack=False)
        for step_idx, uci_tok in enumerate(post_pv_uci[:3]):
            try:
                step_mv = chess.Move.from_uci(uci_tok)
            except ValueError:
                break
            if not bool(step_mv) or step_mv not in probe_b.legal_moves:
                break
            b_next = probe_b.copy(stack=False)
            b_next.push(step_mv)
            if step_idx % 2 == 0:
                step_tactics, _ = detect_move_tactics(
                    probe_b,
                    step_mv,
                    b_next,
                    side_label="opponent",
                    triggered_in="punishment_pv",
                )
                if step_tactics or b_next.is_checkmate():
                    has_sharp_punishment = True
                    break
            probe_b = b_next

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
    mate_distance_change = detect_mate_distance_change(mover_str, eval_before, eval_after)

    is_error_move = category in (
        MoveCategory.BLUNDER,
        MoveCategory.MISTAKE,
        MoveCategory.INACCURACY,
    )
    is_positive_critical = category in (MoveCategory.BRILLIANT, MoveCategory.GREAT)
    phase = detect_game_phase(board_after, ply, in_book=(category == MoveCategory.BOOK))

    # 处理地平线冲突：若错误步的 eval_before.best_move_uci 恰好等于实战走法（浅搜误判），
    # 尝试切换至 PV2 作为替代推荐，彻底避免输出“漏着，请改走原着”的自相矛盾建议！
    best_uci = eval_before.best_move_uci or uci
    if is_error_move and best_uci == uci:
        alt_line = next(
            (ln for ln in eval_before.lines[1:] if ln.pv_uci and ln.pv_uci[0] != uci),
            None,
        )
        if alt_line is not None:
            best_uci = alt_line.pv_uci[0]
            pre_pv_uci = list(alt_line.pv_uci)
        else:
            best_uci = ""
            pre_pv_uci = []

    best_san = _uci_to_san(board_before, best_uci) if best_uci else ""

    # 3. 提取实战盘面战术模式（终局盘面优先生成准确终局结果与真实将军来源）
    tactics: list[TacticalFact] = []
    raw_arrows: list[CandidateArrow] = []

    if termination_after == "checkmate" or board_after.is_checkmate():
        opp_king = board_after.king(not mover_color)
        checkers = sorted(list(board_after.checkers()))
        checker_names = [sq_name(c) for c in checkers] or [sq_name(move.to_square)]
        tactics = [
            TacticalFact(
                motif=TacticalMotifType.MATE_THREAT,
                side="mover",
                triggered_in="played_board",
                actor_square=checker_names[0],
                actor_squares=checker_names,
                target_squares=[sq_name(opp_king)] if opp_king is not None else [],
                fact_summary=f"走出致命将死着法 {san}，彻底封死敌王所有逃生路线，赢得胜利",
            )
        ]
        # 严格从 board_after.checkers() 画将死箭头（精准覆盖闪将杀、易位杀、双将杀）
        if opp_king is not None:
            for idx_c, c_sq in enumerate(checkers):
                raw_arrows.append(
                    CandidateArrow(
                        id=f"MATE_{idx_c + 1}",
                        orig=sq_name(c_sq),
                        dest=sq_name(opp_king),
                        brush=ArrowBrush.BEST_GREEN,
                        reason=f"{san} 终局将死（{sq_name(c_sq)} 将军）",
                        branch_id="played_board",
                        anchor="after_move",
                        ply_offset=0,
                        relation="mate",
                    )
                )
    elif is_terminal_after and termination_after is not None:
        # 逼和、子力不足、五次重复、七十五步自动判和
        draw_summary = _build_terminal_draw_summary(
            termination_after, san, is_error_move=is_error_move
        )
        tactics = [
            TacticalFact(
                motif=TacticalMotifType.DRAW,
                side="opponent" if is_error_move else "mover",
                triggered_in="played_board",
                actor_square=sq_name(move.to_square),
                actor_squares=[sq_name(move.to_square)],
                target_squares=[sq_name(move.to_square)],
                fact_summary=draw_summary,
            )
        ]
        raw_arrows = [
            CandidateArrow(
                id="TERM_DRAW",
                orig=sq_name(move.from_square),
                dest=sq_name(move.to_square),
                brush=ArrowBrush.WARN_AMBER if is_error_move else ArrowBrush.INTENT_BLUE,
                reason=f"{san} 触发{TERMINATION_ZH.get(termination_after, '和棋')}",
                branch_id="played_board",
                anchor="after_move",
                ply_offset=0,
                relation="terminal_draw",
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
        not is_terminal_after
        and eval_after.mate_white is not None
        and (
            (mover_color == chess.WHITE and 0 < eval_after.mate_white <= 3)
            or (mover_color == chess.BLACK and -3 <= eval_after.mate_white < 0)
        )
    ):
        opp_king = board_after.king(not mover_color)
        mate_n = abs(eval_after.mate_white)
        checkers = sorted(list(board_after.checkers()))
        actor_sqs = [sq_name(c) for c in checkers] or [sq_name(move.to_square)]
        tactics.insert(
            0,
            TacticalFact(
                motif=TacticalMotifType.MATE_THREAT,
                side="mover",
                triggered_in="played_board",
                actor_square=actor_sqs[0],
                actor_squares=actor_sqs,
                target_squares=[sq_name(opp_king)] if opp_king is not None else [],
                fact_summary=f"走出 {san} 形成不可阻挡的 {mate_n} 步必杀攻势（将死倒计时）",
            ),
        )

    if not is_terminal_after and eval_after.mate_white:
        attacker = chess.WHITE if eval_after.mate_white > 0 else chess.BLACK
        if attacker != mover_color:
            king_sq = board_after.king(mover_color)
            tactics.insert(0, TacticalFact(
                motif=TacticalMotifType.MATE_THREAT, side="opponent", triggered_in="played_board",
                target_squares=[chess.square_name(king_sq)] if king_sq is not None else [],
                fact_summary=f"引擎找到{'白方' if attacker else '黑方'}可在 {abs(eval_after.mate_white)} 步内强制将死对手",
            ))

    # 额外检查走子方底线弱点（非终局且真有有效底线切入将军威胁时才报告）
    if is_error_move and not is_terminal_after:
        back_rank = detect_back_rank_weakness(
            board_after, mover_color, post_pv_uci=post_pv_uci
        )
        if back_rank is not None:
            tactics.append(back_rank)

    # 4. 提取常规步具体意图（所有终局盘面均不再输出无意义的常规意图如“抢占纵线”）
    if is_terminal_after:
        intents, intent_arrows = [], []
    else:
        intents, intent_arrows = tag_move_intents(
            board_before,
            move,
            board_after,
            phase=phase,
            post_pv_uci=post_pv_uci,
        )

    # 极性颜色铁律：在失误/漏着步中，走子方自己触发的所有表面战术箭头（含双将的两根真实将军子箭头！）
    # 绝不能标成代表危险的 threatRed，统一转为柔和 intentBlue 作为“走子方表面意图”
    if is_error_move:
        sanitized_played_arrows: list[CandidateArrow] = []
        mover_tactic_edges: set[tuple[str, str]] = set()
        for t in tactics:
            if t.side == "mover":
                actors = set(t.actor_squares)
                if t.actor_square:
                    actors.add(t.actor_square)
                for a_sq in actors:
                    for tsq in t.target_squares:
                        mover_tactic_edges.add((a_sq, tsq))

        for arr in raw_arrows:
            if arr.relation != "hanging_piece" and (arr.orig, arr.dest) in mover_tactic_edges:
                sanitized_played_arrows.append(
                    arr.model_copy(
                        update={
                            "brush": ArrowBrush.INTENT_BLUE,
                            "reason": f"走子方表面意图：{arr.reason}",
                        }
                    )
                )
            else:
                sanitized_played_arrows.append(arr)
        raw_arrows = sanitized_played_arrows
        if intent_arrows:
            arr = intent_arrows[0]
            if arr.brush == ArrowBrush.THREAT_RED:
                arr = arr.model_copy(update={"brush": ArrowBrush.INTENT_BLUE})
            raw_arrows.append(arr)
    else:
        if is_positive_critical:
            raw_arrows.insert(
                0,
                CandidateArrow(
                    id="STAR_MV",
                    orig=sq_name(move.from_square),
                    dest=sq_name(move.to_square),
                    brush=ArrowBrush.BEST_GREEN,
                    reason=f"精彩关键着法 {san}",
                    branch_id="played_board",
                    anchor="after_move",
                    ply_offset=0,
                    relation="star_move",
                ),
            )
        raw_arrows.extend(intent_arrows)

    # 5. 关键步与所有不精准/失误/漏着步均构建分支（即使终局逼和失误，也能构建 best_line 演示错过的杀招）
    variations = []
    if tier == CommentaryTier.CRITICAL or is_error_move:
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

    # 6. 显著性降噪与帧锚定白名单封箱
    kept_intents, kept_tactics, kept_arrows, ref_squares = filter_and_package(
        tier=tier,
        from_sq=sq_name(move.from_square),
        to_sq=sq_name(move.to_square),
        intents=intents,
        tactics=tactics,
        variations=variations,
        raw_arrows=raw_arrows,
        is_error_move=is_error_move,
    )

    # 易位着法同时把车的起止格纳入白名单（确保易位将军/易位杀箭头坐标合法）
    rook_mv = castling_rook_move(board_before, move)
    if rook_mv is not None:
        ref_set = set(ref_squares)
        ref_set.add(sq_name(rook_mv[0]))
        ref_set.add(sq_name(rook_mv[1]))
        ref_squares = sorted(ref_set)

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
        is_top_engine_choice=(bool(best_uci) and uci == best_uci),
        opening=opening,
        intents=kept_intents,
        tactics=kept_tactics,
        variations=variations,
        candidate_arrows=kept_arrows,
        referenced_squares=ref_squares,
        termination_after=termination_after,
        winner_after=winner_after,
        legal_moves_count_after=legal_moves_count_after,
        repetition_count_after=eval_after.repetition_count,
        claimable_draw_after=eval_after.claimable_draw,
        mate_distance_change=mate_distance_change,
        skill_tags=_derive_skill_tags(category, kept_intents, kept_tactics, phase.value),
    )
