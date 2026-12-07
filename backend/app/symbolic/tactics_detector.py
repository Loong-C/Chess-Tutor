"""精确几何战术模式识别器（牵制、捉双、串击、闪击、悬子、底线弱点与弃子判定）。"""
from __future__ import annotations

from typing import Literal, Optional

import chess

from app.schemas.move_fact import (
    ArrowBrush,
    CandidateArrow,
    TacticalFact,
    TacticalMotifType,
)
from app.symbolic.board_diff import (
    PIECE_VALUES,
    PIECE_ZH,
    SIDE_ZH,
    best_capture_on_square,
    castling_rook_move,
    is_piece_capture_pin_legal,
    material_balance_cp,
    max_attacker_see_on_square,
    move_captured_square,
    move_vacated_squares,
    piece_label,
    ray_squares_between,
    see_move,
    sq_name,
)

# 8 个射线方向：(df, dr)
ORTHOGONAL_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAGONAL_DIRS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def _walk_ray(
    board: chess.Board, start_sq: chess.Square, df: int, dr: int
) -> list[tuple[chess.Square, chess.Piece]]:
    """从 start_sq 沿 (df, dr) 扫描，返回沿线碰到的前 2 个棋子。"""
    f = chess.square_file(start_sq) + df
    r = chess.square_rank(start_sq) + dr
    found: list[tuple[chess.Square, chess.Piece]] = []
    while 0 <= f < 8 and 0 <= r < 8:
        sq = chess.square(f, r)
        p = board.piece_at(sq)
        if p is not None:
            found.append((sq, p))
            if len(found) == 2:
                break
        f += df
        r += dr
    return found


def _slider_dirs(ptype: chess.PieceType) -> list[tuple[int, int]]:
    if ptype == chess.ROOK:
        return ORTHOGONAL_DIRS
    if ptype == chess.BISHOP:
        return DIAGONAL_DIRS
    if ptype == chess.QUEEN:
        return ORTHOGONAL_DIRS + DIAGONAL_DIRS
    return []


def _pin_existed_before(
    board_before: Optional[chess.Board],
    attacker_color: chess.Color,
    s_sq: chess.Square,
    sq1: chess.Square,
    sq2: chess.Square,
    df: int,
    dr: int,
) -> bool:
    """检查 (s_sq, sq1, sq2) 沿 (df, dr) 的同款牵制/串击在走前是否已原样存在。"""
    if board_before is None:
        return False
    prev_slider = board_before.piece_at(s_sq)
    if prev_slider is None or prev_slider.color != attacker_color:
        return False
    if (df, dr) not in _slider_dirs(prev_slider.piece_type):
        return False
    prev_hits = _walk_ray(board_before, s_sq, df, dr)
    if len(prev_hits) < 2:
        return False
    return prev_hits[0][0] == sq1 and prev_hits[1][0] == sq2


def detect_pins_and_skewers(
    board: chess.Board,
    attacker_color: chess.Color,
    *,
    side_label: Literal["mover", "opponent"],
    triggered_in: Literal["played_board", "punishment_pv", "best_pv"],
    focus_sq: Optional[chess.Square] = None,
    board_before: Optional[chess.Board] = None,
) -> tuple[list[TacticalFact], list[CandidateArrow]]:
    """
    检测 attacker_color 对对手施加的绝对牵制（含新增闪牵制与受钉兵）、相对牵制与串击。
    - 通过比对 board_before，识别走开阻挡子产生的新绝对牵制，同时抑制历史未变化的旧牵制；
    - 校验受钉子是否可沿钉线移动/反吃、以及串击子是否可被当场白吃，避免夸大对手被迫程度。
    """
    facts: list[TacticalFact] = []
    arrows: list[CandidateArrow] = []
    defender_color = not attacker_color

    probe_def = board.copy(stack=False)
    probe_def.turn = defender_color
    def_legal_moves = list(probe_def.legal_moves)

    sliders = (
        board.pieces(chess.BISHOP, attacker_color)
        | board.pieces(chess.ROOK, attacker_color)
        | board.pieces(chess.QUEEN, attacker_color)
    )

    for s_sq in sliders:
        slider = board.piece_at(s_sq)
        if slider is None:
            continue

        s_val = PIECE_VALUES[slider.piece_type]
        for df, dr in _slider_dirs(slider.piece_type):
            hits = _walk_ray(board, s_sq, df, dr)
            if len(hits) < 2:
                continue
            (sq1, p1), (sq2, p2) = hits
            if p1.color != defender_color or p2.color != defender_color:
                continue

            is_newly_formed = not _pin_existed_before(
                board_before, attacker_color, s_sq, sq1, sq2, df, dr
            )
            # 过滤历史旧牵制噪声：若指定了 focus_sq 且既不涉及落子格又不是本步新形成的牵制，则跳过
            if focus_sq is not None and s_sq != focus_sq and sq1 != focus_sq:
                if not (board_before is not None and is_newly_formed):
                    continue

            v1 = PIECE_VALUES[p1.piece_type]
            v2 = PIECE_VALUES[p2.piece_type]

            # 1. 绝对牵制（后方是王，含受钉兵与腾空射线产生的新牵制）
            if p2.piece_type == chess.KING:
                # 仅在受钉兵为本步新形成或滑行子刚落位时报告，避免无关旧兵钉刷屏；
                # 同时过滤“空壳开局兵钉”（如意大利开局无 c3 时的 ...Bb4 钉住 3 子保护且未承担攻防的 d2 兵、且可被 c2-c3 顺手垫线驱赶）
                if p1.piece_type == chess.PAWN:
                    if not is_newly_formed and focus_sq is not None and s_sq != focus_sq:
                        continue
                    pawn_attacks = board.attacks(sq1)
                    loses_capture_or_defense = any(
                        (
                            (tp := board.piece_at(psq)) is not None
                            and (
                                tp.color == attacker_color
                                or (tp.color == defender_color and board.is_attacked_by(attacker_color, psq))
                            )
                        )
                        for psq in pawn_attacks
                    )
                    pawn_defenders_cnt = len(board.attackers(defender_color, sq1))
                    # 若该兵受多子稳固保护（>=2）且未承担任何实际吃子或护子任务，则不构成实质战术牵制
                    if not loses_capture_or_defense and pawn_defenders_cnt >= 2:
                        continue

                # 检查受钉棋子 p1 自身是否可以沿牵制线合法移动或直接反吃牵制子 s_sq
                p1_legal_moves = [m for m in def_legal_moves if m.from_square == sq1]
                p1_can_capture_pinner = any(m.to_square == s_sq for m in p1_legal_moves)
                if p1_can_capture_pinner:
                    cap_mv = next(m for m in p1_legal_moves if m.to_square == s_sq)
                    cap_see_def = see_move(probe_def, cap_mv)
                    # 若被钉子直接反吃牵制子就能白赢（如把车送到无保护射线上），不算有效牵制
                    if cap_see_def >= 150:
                        continue

                if p1.piece_type == chess.PAWN:
                    # 说明兵具体丧失的斜吃/推进自由度
                    if df == 0:
                        pin_desc = f"后面是{piece_label(p2, sq2)}，该兵无法斜向吃子离开 {chess.FILE_NAMES[chess.square_file(sq1)]} 线"
                    elif dr == 0:
                        pin_desc = f"后面是{piece_label(p2, sq2)}，该兵被钉在横线上，不能推进或斜吃"
                    else:
                        pin_desc = f"后面是{piece_label(p2, sq2)}，该兵被钉在斜线上无法自由推进或偏离吃子"
                    is_forced_pin = not p1_can_capture_pinner
                elif p1_can_capture_pinner:
                    pin_desc = (
                        f"后面是{piece_label(p2, sq2)}，它无法离开牵制线"
                        f"（但仍可沿线反吃 {sq_name(s_sq)} 或沿线移动）"
                    )
                    is_forced_pin = False
                elif p1_legal_moves:
                    pin_desc = f"后面是{piece_label(p2, sq2)}，它无法横离牵制线（只能沿线移动）"
                    is_forced_pin = True
                else:
                    pin_desc = f"后面就是{piece_label(p2, sq2)}，因此它动弹不得"
                    is_forced_pin = True

                facts.append(
                    TacticalFact(
                        motif=TacticalMotifType.ABSOLUTE_PIN,
                        side=side_label,
                        triggered_in=triggered_in,
                        actor_square=sq_name(s_sq),
                        actor_squares=[sq_name(s_sq)],
                        target_squares=[sq_name(sq1), sq_name(sq2)],
                        ray_squares=ray_squares_between(s_sq, sq2),
                        is_forced=is_forced_pin,
                        fact_summary=(
                            f"{piece_label(slider, s_sq)}绝对牵制了{piece_label(p1, sq1)}"
                            f"（{pin_desc}）"
                        ),
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="T_PIN",
                        orig=sq_name(s_sq),
                        dest=sq_name(sq2),
                        brush=ArrowBrush.WARN_AMBER,
                        reason=f"{sq_name(s_sq)} 牵制 {sq_name(sq1)} 至 {sq_name(sq2)}",
                        relation="absolute_pin",
                    )
                )
                continue

            # 2. 相对牵制（前方子保护后方更高价值子，且后方子价值高于滑行子或没有保护）
            if (
                p1.piece_type != chess.PAWN
                and v2 > v1
                and (v2 >= s_val + 150 or not board.attackers(defender_color, sq2))
            ):
                # 若牵制子本身立刻能被对手白吃，不构成有效牵制
                pinner_cap_see, _ = max_attacker_see_on_square(board, s_sq, defender_color)
                if pinner_cap_see >= 150:
                    continue

                facts.append(
                    TacticalFact(
                        motif=TacticalMotifType.RELATIVE_PIN,
                        side=side_label,
                        triggered_in=triggered_in,
                        actor_square=sq_name(s_sq),
                        actor_squares=[sq_name(s_sq)],
                        target_squares=[sq_name(sq1), sq_name(sq2)],
                        ray_squares=ray_squares_between(s_sq, sq2),
                        fact_summary=(
                            f"{piece_label(slider, s_sq)}牵制了{piece_label(p1, sq1)}——"
                            f"一旦移开，后面的{piece_label(p2, sq2)}就会暴露在攻击下"
                        ),
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="T_RPIN",
                        orig=sq_name(s_sq),
                        dest=sq_name(sq2),
                        brush=ArrowBrush.WARN_AMBER,
                        reason=f"{sq_name(s_sq)} 牵制 {sq_name(sq1)} 瞄准 {sq_name(sq2)}",
                        relation="relative_pin",
                    )
                )
                continue

            # 3. 串击（Skewer）：直接攻击高价值子 p1（如王或后），背后潜伏可吃子 p2
            if (p1.piece_type == chess.KING or v1 >= s_val + 150) and v2 >= 300:
                # 合法应手反制检查：如果对手能直接吃掉串击的滑行子（如 Bc3 遭 ...Qxc3），则不构成有效串击！
                skewer_refute_see, _ = max_attacker_see_on_square(board, s_sq, defender_color)
                if skewer_refute_see >= 100:
                    continue
                p1_cap_pinner = next(
                    (m for m in def_legal_moves if m.from_square == sq1 and m.to_square == s_sq),
                    None,
                )
                if p1_cap_pinner is not None and see_move(probe_def, p1_cap_pinner) >= 0:
                    continue

                # 验证前子每种解围方式之后，攻击者是否仍能兑现收益。
                gains = []
                for reply in def_legal_moves:
                    reply_board = probe_def.copy(stack=False)
                    reply_board.push(reply)
                    targets = [sq2] if reply.from_square == sq1 else [sq1, sq2]
                    gains.append(max((
                        see_move(reply_board, capture)
                        for capture in reply_board.generate_legal_captures(
                            from_mask=chess.BB_SQUARES[s_sq]
                        )
                        if capture.to_square in targets
                    ), default=0))
                see_back = min(gains, default=0)
                if see_back >= 200:
                    facts.append(
                        TacticalFact(
                            motif=TacticalMotifType.SKEWER,
                            side=side_label,
                            triggered_in=triggered_in,
                            actor_square=sq_name(s_sq),
                            actor_squares=[sq_name(s_sq)],
                            target_squares=[sq_name(sq1), sq_name(sq2)],
                            ray_squares=ray_squares_between(s_sq, sq2),
                            see_gain_cp=see_back,
                            fact_summary=(
                                f"{piece_label(slider, s_sq)}串击{piece_label(p1, sq1)}，"
                                f"沿同一射线威胁后面的{piece_label(p2, sq2)}"
                            ),
                        )
                    )
                    arrows.append(
                        CandidateArrow(
                            id="T_SKEW",
                            orig=sq_name(s_sq),
                            dest=sq_name(sq2),
                            brush=ArrowBrush.THREAT_RED,
                            reason=f"{sq_name(s_sq)} 串击 {sq_name(sq1)} 与 {sq_name(sq2)}",
                            relation="skewer",
                        )
                    )

    return facts, arrows


def detect_fork(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    *,
    side_label: Literal["mover", "opponent"],
    triggered_in: Literal["played_board", "punishment_pv", "best_pv"],
) -> tuple[Optional[TacticalFact], list[CandidateArrow]]:
    """
    检测刚落子到 to_sq 的棋子是否制造了真实可执行的击双/双重攻击（Fork / Double Attack）：
    - 尊重绝对牵制（受绝对牵制的棋子无法横向吃子，不能算作击双）；
    - 验证对手是否能直接白吃击双子（含将军击双如 Nd6+ 被 exd6 当场吃掉的反例）；
    - 严格区分战术显著度 salience_score 与可复核交换值 see_gain_cp。
    """
    mover_color = board_before.turn
    opp_color = not mover_color
    rook_move = castling_rook_move(board_before, move)
    to_sq = rook_move[1] if rook_move else move.to_square
    mover_piece = board_after.piece_at(to_sq)
    if mover_piece is None or mover_piece.piece_type == chess.KING:
        return None, []

    # 合法反制校验：即使带将（如 Nd6+），若落子格马上能被对手合法白吃且净亏 >= 150cp（如 ...exd6），不是有效击双
    probe_self_see = see_move(board_before, move)
    opp_cap_actor_see, capture_actor = best_capture_on_square(board_after, to_sq, opp_color)
    if capture_actor is not None and opp_cap_actor_see >= 0:
        return None, []
    if probe_self_see <= -200 and not board_after.is_check():
        return None, []

    mover_val = PIECE_VALUES[mover_piece.piece_type]
    probe_next = board_after.copy(stack=False)
    probe_next.turn = mover_color
    opp_king_sq = board_after.king(opp_color)
    weak_king_pawn_sq = chess.F7 if opp_color == chess.BLACK else chess.F2

    # 计算直接攻击格（必须遵守绝对牵制！）+ 友方同射线滑行子电池阵（X-Ray Battery）
    direct_attacks = board_after.attacks(to_sq)
    xray_battery_targets: dict[chess.Square, chess.Square] = {}
    if mover_piece.piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP):
        for df, dr in _slider_dirs(mover_piece.piece_type):
            hits = _walk_ray(board_after, to_sq, df, dr)
            if len(hits) == 2:
                (sq1, p1), (sq2, p2) = hits
                if p1.color == mover_color and p2.color == opp_color:
                    if (df, dr) in _slider_dirs(p1.piece_type):
                        # 电池阵前子也需合法指向目标（非违背牵制）
                        if is_piece_capture_pin_legal(probe_next, sq1, sq2, mover_color):
                            xray_battery_targets[sq2] = sq1

    all_target_squares = set(direct_attacks) | set(xray_battery_targets)
    # tuple: (sq, piece, rank_score, verified_see_cp, is_pawn)
    targets: list[tuple[chess.Square, chess.Piece, int, Optional[int], bool]] = []
    for t_sq in all_target_squares:
        t_piece = board_after.piece_at(t_sq)
        if t_piece is None or t_piece.color != opp_color:
            continue
        t_val = PIECE_VALUES[t_piece.piece_type]
        is_xray_hit = t_sq in xray_battery_targets

        # 直接攻击目标必须满足绝对牵制合法性（受钉兵/马/象不能吃离钉线的子！）
        if not is_xray_hit and t_piece.piece_type != chess.KING:
            if not is_piece_capture_pin_legal(probe_next, to_sq, t_sq, mover_color):
                continue

        if t_piece.piece_type == chess.KING:
            if not is_xray_hit:
                targets.append((t_sq, t_piece, 20000, None, False))
            continue

        promotion = chess.QUEEN if mover_piece.piece_type == chess.PAWN and chess.square_rank(t_sq) in (0, 7) else None
        capture = chess.Move(to_sq, t_sq, promotion=promotion)
        if t_piece.piece_type == chess.PAWN:
            defenders = board_after.attackers(opp_color, t_sq)
            attacker_count = len(board_after.attackers(mover_color, t_sq)) + (1 if is_xray_hit else 0)
            is_undefended = len(defenders) == 0 and not is_xray_hit
            is_king_weak_battery = (
                (t_sq == weak_king_pawn_sq or (opp_king_sq is not None and chess.square_distance(t_sq, opp_king_sq) == 1))
                and attacker_count >= 2
                and attacker_count >= len(defenders)
            )
            if is_undefended:
                verified = see_move(probe_next, capture)
                targets.append((t_sq, t_piece, 130, verified, True))
            elif is_king_weak_battery:
                # 电池阵集火 f7 等王前弱兵：若可直接吃则计算真实 SEE，否则 see_gain_cp 留空（不拿启发式常量 160 冒充 SEE）
                if is_xray_hit:
                    verified_opt, _ = best_capture_on_square(probe_next, t_sq, mover_color)
                    verified_val: Optional[int] = verified_opt if verified_opt > 0 else None
                else:
                    v_raw = see_move(probe_next, capture)
                    verified_val = v_raw if v_raw > 0 else None
                targets.append((t_sq, t_piece, 160, verified_val, True))
            elif not is_xray_hit:
                cap_see = see_move(probe_next, capture)
                if cap_see >= 90 and attacker_count > len(defenders):
                    targets.append((t_sq, t_piece, 110, cap_see, True))
            continue

        if is_xray_hit:
            continue
        cap_see = see_move(probe_next, capture)
        if t_val > mover_val or cap_see >= 150:
            targets.append((t_sq, t_piece, max(cap_see, t_val - mover_val), cap_see, False))

    if len(targets) < 2:
        return None, []

    non_pawn_targets = [t for t in targets if not t[4]]
    pawn_targets = [t for t in targets if t[4]]

    valid_double_attack = (
        len(non_pawn_targets) >= 2
        or (len(non_pawn_targets) >= 1 and len(pawn_targets) >= 1 and non_pawn_targets[0][2] >= 300)
        or (
            mover_piece.piece_type in (chess.QUEEN, chess.KNIGHT, chess.BISHOP, chess.ROOK)
            and len(pawn_targets) >= 2
            and any(p[2] >= 160 for p in pawn_targets)
        )
    )
    if not valid_double_attack:
        return None, []

    targets.sort(key=lambda x: x[2], reverse=True)
    top_targets = targets[:2]
    target_names = [piece_label(p, s) for s, p, _, _, _ in top_targets]

    # 只将真正可复核的 SEE 填入 see_gain_cp；显著度排序分单独存入 salience_score
    verified_sees = [v for _, _, _, v, _ in top_targets if v is not None]
    verified_gain_cp: Optional[int] = min(verified_sees) if verified_sees else None
    salience_score = min(top_targets[0][2], top_targets[1][2])

    actors = [xray_battery_targets.get(s, to_sq) for s, *_ in top_targets]
    battery_note = "与前方滑行子组成电池，联合" if any(s != to_sq for s in actors) else ""
    fact = TacticalFact(
        motif=TacticalMotifType.FORK,
        side=side_label,
        triggered_in=triggered_in,
        actor_square=sq_name(to_sq),
        actor_squares=list(dict.fromkeys(map(sq_name, [to_sq, *actors]))),
        attack_edges=[(sq_name(actor), sq_name(target[0])) for actor, target in zip(actors, top_targets)],
        is_forced=False,
        target_squares=[sq_name(s) for s, _, _, _, _ in top_targets],
        see_gain_cp=verified_gain_cp,
        salience_score=salience_score,
        fact_summary=(
            f"{piece_label(mover_piece, to_sq)}{battery_note}发动击双，同时瞄准"
            f"{target_names[0]}与{target_names[1]}"
        ),
    )
    arrows = [
        CandidateArrow(
            id=f"T_FORK_{i+1}",
            orig=sq_name(actors[i]),
            dest=sq_name(s),
            brush=ArrowBrush.THREAT_RED,
            reason=f"击双瞄准目标 {sq_name(s)}",
            relation="fork",
        )
        for i, (s, _, _, _, _) in enumerate(top_targets)
    ]
    return fact, arrows


def _discovered_attacks(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    *,
    side_label: Literal["mover", "opponent"],
    triggered_in: Literal["played_board", "punishment_pv", "best_pv"],
) -> tuple[list[TacticalFact], list[CandidateArrow]]:
    """
    检测棋子移开（含吃过路兵同时腾空起点格与受害兵格）后是否揭露了己方滑行子的闪击/闪将/双将。
    双将时精确登记全部真实将军来源（board_after.checkers()），绝不硬编码 move.to_square。
    """
    mover_color = board_before.turn
    opp_color = not mover_color
    to_sq = move.to_square
    vacated_squares = move_vacated_squares(board_before, move)

    # 1. 双将检测：全部来自 board_after.checkers()
    if board_after.is_check() and len(board_after.checkers()) >= 2:
        checker_sq_list = sorted(list(board_after.checkers()))
        checker_names = [sq_name(s) for s in checker_sq_list]
        king_sq = board_after.king(opp_color)
        fact = TacticalFact(
            motif=TacticalMotifType.DOUBLE_CHECK,
            side=side_label,
            triggered_in=triggered_in,
            actor_square=checker_names[0],
            actor_squares=checker_names,
            target_squares=[sq_name(king_sq)] if king_sq is not None else [],
            fact_summary=f"走出致命双将（{', '.join(checker_names)} 同时将军敌王），对手被迫动王",
        )
        arrows = []
        if king_sq is not None:
            for i, csq in enumerate(checker_sq_list):
                arrows.append(
                    CandidateArrow(
                        id=f"T_DCHK_{i+1}",
                        orig=sq_name(csq),
                        dest=sq_name(king_sq),
                        brush=ArrowBrush.THREAT_RED,
                        reason="双将攻击射线",
                        relation="double_check",
                    )
                )
        return [fact], arrows

    hits: list[tuple[TacticalFact, CandidateArrow]] = []
    sliders = (
        board_after.pieces(chess.BISHOP, mover_color)
        | board_after.pieces(chess.ROOK, mover_color)
        | board_after.pieces(chess.QUEEN, mover_color)
    )
    probe_next = board_after.copy(stack=False)
    probe_next.turn = mover_color

    for s_sq in sliders:
        if s_sq == to_sq:
            continue
        slider = board_after.piece_at(s_sq)
        if slider is None:
            continue
        # 若滑行子在走前原本不在此格（如易位车从 h1 到 f1），不属于闪击（属于易位直接进攻/将军）
        if board_before.piece_at(s_sq) != slider:
            continue
        before_attacks = board_before.attacks(s_sq)
        after_attacks = board_after.attacks(s_sq)
        new_attacks = after_attacks & ~before_attacks
        if not new_attacks:
            continue

        # 确认新露出的射线经过了任意腾空格（支持吃过路兵移走受害兵格如 d5！）
        for t_sq in new_attacks:
            if t_sq == to_sq:
                continue
            between = chess.SquareSet.between(s_sq, t_sq)
            cleared_sq = next((v for v in vacated_squares if v in between), None)
            if cleared_sq is None:
                continue
            t_piece = board_after.piece_at(t_sq)
            if t_piece is None or t_piece.color != opp_color:
                continue

            if t_piece.piece_type == chess.KING:
                clear_phrase = (
                    f"吃过路兵清空 {sq_name(cleared_sq)} 格"
                    if board_before.is_en_passant(move) and cleared_sq != move.from_square
                    else f"移开 {sq_name(cleared_sq)}"
                )
                fact = TacticalFact(
                    motif=TacticalMotifType.DISCOVERED_CHECK,
                    side=side_label,
                    triggered_in=triggered_in,
                    actor_square=sq_name(s_sq),
                    actor_squares=[sq_name(s_sq)],
                    target_squares=[sq_name(t_sq)],
                    ray_squares=ray_squares_between(s_sq, t_sq),
                    fact_summary=(
                        f"{clear_phrase}后揭露了"
                        f"{piece_label(slider, s_sq)}对{piece_label(t_piece, t_sq)}的闪将"
                    ),
                )
                hits.append((fact,
                    CandidateArrow(
                        id="T_DCHECK",
                        orig=sq_name(s_sq),
                        dest=sq_name(t_sq),
                        brush=ArrowBrush.THREAT_RED,
                        reason=f"{sq_name(s_sq)} 闪将敌王",
                        relation="discovered_check",
                    )
                ))
                continue

            if t_piece.piece_type != chess.PAWN:
                if not is_piece_capture_pin_legal(probe_next, s_sq, t_sq, mover_color):
                    continue
                cap_see = see_move(probe_next, chess.Move(s_sq, t_sq))
                if (
                    PIECE_VALUES[t_piece.piece_type] > PIECE_VALUES[slider.piece_type]
                    or cap_see >= 180
                ):
                    clear_phrase = (
                        f"吃过路兵清空 {sq_name(cleared_sq)} 格"
                        if board_before.is_en_passant(move) and cleared_sq != move.from_square
                        else f"移开 {sq_name(cleared_sq)}"
                    )
                    fact = TacticalFact(
                        motif=TacticalMotifType.DISCOVERED_ATTACK,
                        side=side_label,
                        triggered_in=triggered_in,
                        actor_square=sq_name(s_sq),
                        actor_squares=[sq_name(s_sq)],
                        target_squares=[sq_name(t_sq)],
                        ray_squares=ray_squares_between(s_sq, t_sq),
                        see_gain_cp=cap_see,
                        fact_summary=(
                            f"{clear_phrase}触发闪击，"
                            f"暴露出{piece_label(slider, s_sq)}对{piece_label(t_piece, t_sq)}的直接打击"
                        ),
                    )
                    hits.append((fact,
                        CandidateArrow(
                            id="T_DATK",
                            orig=sq_name(s_sq),
                            dest=sq_name(t_sq),
                            brush=ArrowBrush.THREAT_RED,
                            reason=f"{sq_name(s_sq)} 闪击 {sq_name(t_sq)}",
                            relation="discovered_attack",
                        )
                    ))

    hits.sort(key=lambda hit: hit[0].motif != TacticalMotifType.DISCOVERED_CHECK)
    return [fact for fact, _ in hits], [arrow for _, arrow in hits]


def detect_discovered_attack(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    *,
    side_label: Literal["mover", "opponent"],
    triggered_in: Literal["played_board", "punishment_pv", "best_pv"],
) -> tuple[Optional[TacticalFact], list[CandidateArrow]]:
    facts, arrows = _discovered_attacks(
        board_before, move, board_after, side_label=side_label, triggered_in=triggered_in
    )
    if not facts:
        return None, []
    first = facts[0]
    return first, [a for a in arrows if a.orig in first.actor_squares and a.dest in first.target_squares]


def detect_hanging_pieces(
    board_after: chess.Board,
    mover_color: chess.Color,
    *,
    post_pv_uci: list[str],
    is_error_move: bool,
) -> tuple[list[TacticalFact], list[CandidateArrow]]:
    """
    检测走子方在走完本步后留下的无保护悬子/送吃目标（含合法吃过路兵目标）：
    - 严格把 (move, captured_sq, see_val) 作为不可拆开的成对记录；
    - 仅当引擎惩罚首着 pv_first_move 同样以正收益（>= min_see_threshold）吃该子时才对齐它，
      绝不把甲棋子的 SEE 记到乙棋子头上！
    """
    opp_color = not mover_color
    facts: list[TacticalFact] = []
    arrows: list[CandidateArrow] = []

    pv_first_move: Optional[chess.Move] = None
    pv_first_captured_sq: Optional[chess.Square] = None
    if post_pv_uci:
        try:
            cand_pv = chess.Move.from_uci(post_pv_uci[0])
            if bool(cand_pv) and cand_pv in board_after.legal_moves:
                pv_first_move = cand_pv
                pv_first_captured_sq = move_captured_square(board_after, pv_first_move)
        except ValueError:
            pv_first_move = None
            pv_first_captured_sq = None

    min_see_threshold = 90 if is_error_move else 200
    # tuple: (priority_score, target_sq, target_piece, chosen_move, chosen_see)
    candidates: list[tuple[int, chess.Square, chess.Piece, chess.Move, int]] = []

    for sq, piece in board_after.piece_map().items():
        if piece.color != mover_color or piece.piece_type == chess.KING:
            continue

        best_see, best_mv = best_capture_on_square(board_after, sq, opp_color)
        if best_mv is None or best_see < min_see_threshold:
            continue

        if not is_error_move and sq != pv_first_captured_sq:
            continue

        chosen_mv = best_mv
        chosen_see = best_see

        # 仅当 PV 首着实际吃的就是 sq，且该着自身的 SEE 也满足获利阈值时，成对替换为 (pv_first_move, pv_see)
        if pv_first_move is not None and pv_first_captured_sq == sq:
            pv_see = see_move(board_after, pv_first_move)
            if pv_see >= min_see_threshold:
                chosen_mv = pv_first_move
                chosen_see = pv_see

        priority_score = chosen_see + (500 if sq == pv_first_captured_sq else 0)
        candidates.append((priority_score, sq, piece, chosen_mv, chosen_see))

    candidates.sort(key=lambda x: x[0], reverse=True)
    for _, sq, piece, chosen_mv, chosen_see in candidates[:2]:
        att_sq = chosen_mv.from_square
        att_piece = board_after.piece_at(att_sq)
        is_ep_cap = board_after.is_en_passant(chosen_mv)
        cap_san = board_after.san(chosen_mv) if chosen_mv in board_after.legal_moves else ""
        if is_ep_cap:
            summary = (
                f"{piece_label(piece, sq)}双步挺出后暴露在过路兵打击下，"
                f"对手的{piece_label(att_piece, att_sq)}可直接走 {cap_san} 吃过路兵获利"
            )
            arrow_reason = f"可走 {cap_san} 吃过路兵吃掉 {sq_name(sq)}"
        else:
            summary = (
                f"{piece_label(piece, sq)}没有足够保护，"
                f"对手的{piece_label(att_piece, att_sq)}可以直接吃掉获利"
            )
            arrow_reason = f"直接攻击失守的 {sq_name(sq)}"

        facts.append(
            TacticalFact(
                motif=TacticalMotifType.HANGING_PIECE,
                side="opponent",
                triggered_in="played_board",
                actor_square=sq_name(att_sq),
                actor_squares=[sq_name(att_sq)],
                target_squares=[sq_name(sq)],
                see_gain_cp=chosen_see,
                fact_summary=summary,
            )
        )
        arrows.append(
            CandidateArrow(
                id=f"T_HANG_{sq_name(sq)}",
                orig=sq_name(att_sq),
                dest=sq_name(chosen_mv.to_square),
                brush=ArrowBrush.THREAT_RED,
                reason=arrow_reason,
                relation="hanging_piece",
            )
        )

    return facts, arrows


def detect_back_rank_weakness(
    board: chess.Board,
    color: chess.Color,
    *,
    post_pv_uci: Optional[list[str]] = None,
) -> Optional[TacticalFact]:
    """
    检测某方王是否存在可兑现的底线杀隐患：
    - 王在底线且前排 3 格均无逃生格；
    - 严格剔除自损送子将军（如白送整后的 ...Qe1+ 遭 Rxe1）：
      直接底线将军必须是将死或 SEE >= 0（非白送），否则仅在惩罚主变中确实形成有效底线打击或将死时报告。
    """
    king_sq = board.king(color)
    if king_sq is None:
        return None
    back_rank = 0 if color == chess.WHITE else 7
    if chess.square_rank(king_sq) != back_rank:
        return None

    opp = not color
    if not (board.pieces(chess.ROOK, opp) | board.pieces(chess.QUEEN, opp)):
        return None

    front_rank = 1 if color == chess.WHITE else 6
    kf = chess.square_file(king_sq)
    escape_available = False
    for df in (-1, 0, 1):
        nf = kf + df
        if 0 <= nf < 8:
            front_sq = chess.square(nf, front_rank)
            occ = board.piece_at(front_sq)
            if (occ is None or occ.color == opp) and not board.is_attacked_by(opp, front_sq):
                escape_available = True
                break

    if escape_available:
        return None

    back_rank_exploited = False
    if board.turn == opp:
        for mv in board.legal_moves:
            p = board.piece_at(mv.from_square)
            if (
                p is not None
                and p.piece_type in (chess.ROOK, chess.QUEEN)
                and chess.square_rank(mv.to_square) == back_rank
                and board.gives_check(mv)
            ):
                b_chk = board.copy(stack=False)
                b_chk.push(mv)
                if b_chk.is_checkmate():
                    back_rank_exploited = True
                    break


    if not back_rank_exploited and post_pv_uci:
        probe = board.copy(stack=False)
        for uci_tok in post_pv_uci[:5]:
            try:
                mv = chess.Move.from_uci(uci_tok)
            except ValueError:
                break
            if not bool(mv) or mv not in probe.legal_moves:
                break
            mover_p = probe.piece_at(mv.from_square)
            gives_chk = probe.gives_check(mv)

            probe.push(mv)
            if (
                mover_p is not None
                and mover_p.color == opp
                and mover_p.piece_type in (chess.ROOK, chess.QUEEN)
                and chess.square_rank(mv.to_square) == back_rank
                and gives_chk
                and probe.is_checkmate()
            ):
                back_rank_exploited = True
                break

    if not back_rank_exploited:
        return None

    return TacticalFact(
        motif=TacticalMotifType.BACK_RANK_WEAKNESS,
        side="opponent",
        triggered_in="played_board",
        target_squares=[sq_name(king_sq)],
        fact_summary=f"{SIDE_ZH[color]}的王被困在底线 {sq_name(king_sq)} 缺乏透气逃生格，对手可趁机切入底线制造底线杀",
    )


def detect_sacrifice_motif(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    post_pv_uci: list[str],
) -> bool:
    """
    判断本步是否包含真实弃子特征（供妙手 !! 分类器使用）：
    1. 走子直接踏入 SEE <= -150cp 的受攻格（主动弃子/弃兵攻王），或
    2. 主动新留下一枚价值 >= 轻子的己方棋子任对手白吃，且相对于走前盘面净投入至少 150cp
       （彻底排除等值兑车 Rxg8 Rxg8 这类平兑子被误判为弃子！）。
    """
    if not bool(move) or move == chess.Move.null():
        return False

    mover_color = board_before.turn
    opp_color = not mover_color

    # 条件 A：主动将子送到亏损交换格（如 16. Qb8+!!）
    move_see = see_move(board_before, move)
    if move_see <= -150:
        return True

    mat_before = material_balance_cp(board_before, mover_color)
    mat_after = material_balance_cp(board_after, mover_color)
    immediate_gain = mat_after - mat_before

    pv0: Optional[chess.Move] = None
    pv0_cap_sq: Optional[chess.Square] = None
    if post_pv_uci:
        try:
            cand = chess.Move.from_uci(post_pv_uci[0])
            if bool(cand) and cand in board_after.legal_moves:
                pv0 = cand
                pv0_cap_sq = move_captured_square(board_after, pv0)
        except ValueError:
            pv0 = None

    # 条件 B：无视或新暴露另一枚轻重子，且对手吃掉该子后，己方相对走前确有净子力投入（<= -150cp）
    for sq, piece in board_after.piece_map().items():
        if sq == move.to_square:
            continue
        if piece.color != mover_color or piece.piece_type in (chess.KING, chess.PAWN):
            continue
        see_after, cap_mv = best_capture_on_square(board_after, sq, opp_color)
        if cap_mv is None or see_after < 200:
            continue

        # 关键防等值兑子校验：例如 Rxg8 先赚了 +500，若对手改吃 a1 车 (-500)，净差为 0，绝非弃子！
        net_vs_before_if_accepted = immediate_gain - see_after
        if net_vs_before_if_accepted > -150:
            continue

        see_before, _ = best_capture_on_square(board_before, sq, opp_color)
        newly_offered = see_before < 150
        accepted_in_pv = (pv0 is not None and pv0_cap_sq == sq)

        if not (newly_offered or accepted_in_pv):
            continue

        # 若 PV 存在且对手第一步并未吃这颗子（说明吃子有陷阱或非主线），验证若对手硬吃是否仍形成弃子投入
        if accepted_in_pv:
            return True
        if newly_offered and (pv0 is None or (pv0_cap_sq is None)):
            return True

    return False


def detect_move_tactics(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    *,
    side_label: Literal["mover", "opponent"] = "mover",
    triggered_in: Literal["played_board", "punishment_pv", "best_pv"] = "played_board",
    post_pv_uci: Optional[list[str]] = None,
    is_error_move: bool = False,
) -> tuple[list[TacticalFact], list[CandidateArrow]]:
    """综合提取单步棋局的几何战术事实与对应箭头候选。"""
    mover_color = board_before.turn
    facts: list[TacticalFact] = []
    arrows: list[CandidateArrow] = []

    # 1. 捉双
    fork_fact, fork_arrows = detect_fork(
        board_before, move, board_after, side_label=side_label, triggered_in=triggered_in
    )
    if fork_fact:
        facts.append(fork_fact)
        arrows.extend(fork_arrows)

    # 2. 闪击 / 闪将 / 双将
    disc_facts, disc_arrows = _discovered_attacks(
        board_before, move, board_after, side_label=side_label, triggered_in=triggered_in
    )
    facts.extend(disc_facts)
    arrows.extend(disc_arrows)

    # 3. 牵制与串击（比对 board_before，既捕捉新形成的闪牵制与受钉兵，又抑制历史旧牵制）
    pin_facts, pin_arrows = detect_pins_and_skewers(
        board_after,
        mover_color,
        side_label=side_label,
        triggered_in=triggered_in,
        focus_sq=move.to_square,
        board_before=board_before,
    )
    facts.extend(pin_facts)
    arrows.extend(pin_arrows)

    # 4. 实战盘面悬子检测：仅在失误/漏着/不精准步时报告，避免将妙手弃子或正常兑子误报为悬子
    if triggered_in == "played_board" and is_error_move:
        hang_facts, hang_arrows = detect_hanging_pieces(
            board_after,
            mover_color,
            post_pv_uci=post_pv_uci or [],
            is_error_move=True,
        )
        facts.extend(hang_facts)
        arrows.extend(hang_arrows)

    return facts, arrows
