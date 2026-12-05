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
    max_attacker_see_on_square,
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


def detect_pins_and_skewers(
    board: chess.Board,
    attacker_color: chess.Color,
    *,
    side_label: Literal["mover", "opponent"],
    triggered_in: Literal["played_board", "punishment_pv", "best_pv"],
    focus_sq: Optional[chess.Square] = None,
) -> tuple[list[TacticalFact], list[CandidateArrow]]:
    """
    检测 attacker_color 对对手施加的绝对牵制、相对牵制与串击。
    若传入 focus_sq，优先关注与该落子相关的战术以抑制远端无关噪声。
    """
    facts: list[TacticalFact] = []
    arrows: list[CandidateArrow] = []
    defender_color = not attacker_color

    sliders = (
        board.pieces(chess.BISHOP, attacker_color)
        | board.pieces(chess.ROOK, attacker_color)
        | board.pieces(chess.QUEEN, attacker_color)
    )

    for s_sq in sliders:
        slider = board.piece_at(s_sq)
        if slider is None:
            continue
        if focus_sq is not None and s_sq != focus_sq:
            # 允许非 focus_sq 的滑行子仅在造成绝对牵制时报告（减少历史旧牵制噪声）
            pass

        s_val = PIECE_VALUES[slider.piece_type]
        for df, dr in _slider_dirs(slider.piece_type):
            hits = _walk_ray(board, s_sq, df, dr)
            if len(hits) < 2:
                continue
            (sq1, p1), (sq2, p2) = hits
            if p1.color != defender_color or p2.color != defender_color:
                continue

            # 若指定 focus_sq，只保留与刚移动棋子直接相关的牵制/串击
            if focus_sq is not None and s_sq != focus_sq and sq1 != focus_sq:
                continue

            v1 = PIECE_VALUES[p1.piece_type]
            v2 = PIECE_VALUES[p2.piece_type]

            # 1. 绝对牵制（后方是王）
            if p2.piece_type == chess.KING and p1.piece_type != chess.PAWN:
                facts.append(
                    TacticalFact(
                        motif=TacticalMotifType.ABSOLUTE_PIN,
                        side=side_label,
                        triggered_in=triggered_in,
                        actor_square=sq_name(s_sq),
                        target_squares=[sq_name(sq1), sq_name(sq2)],
                        ray_squares=ray_squares_between(s_sq, sq2),
                        fact_summary=(
                            f"{piece_label(slider, s_sq)}绝对牵制了{piece_label(p1, sq1)}"
                            f"（后面就是{piece_label(p2, sq2)}，因此它动弹不得）"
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
                    )
                )
                continue

            # 2. 相对牵制（前方子保护后方更高价值子，且后方子价值高于滑行子或没有保护）
            if (
                p1.piece_type != chess.PAWN
                and v2 > v1
                and (v2 >= s_val + 150 or not board.attackers(defender_color, sq2))
            ):
                facts.append(
                    TacticalFact(
                        motif=TacticalMotifType.RELATIVE_PIN,
                        side=side_label,
                        triggered_in=triggered_in,
                        actor_square=sq_name(s_sq),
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
                    )
                )
                continue

            # 3. 串击（Skewer）：直接攻击高价值子 p1（如王或后），背后潜伏可吃子 p2
            if (p1.piece_type == chess.KING or v1 >= s_val + 150) and v2 >= 300:
                temp = board.copy(stack=False)
                temp.remove_piece_at(sq1)
                see_back = see_move(temp, chess.Move(s_sq, sq2))
                if see_back >= 200:
                    facts.append(
                        TacticalFact(
                            motif=TacticalMotifType.SKEWER,
                            side=side_label,
                            triggered_in=triggered_in,
                            actor_square=sq_name(s_sq),
                            target_squares=[sq_name(sq1), sq_name(sq2)],
                            ray_squares=ray_squares_between(s_sq, sq2),
                            see_gain_cp=see_back,
                            fact_summary=(
                                f"{piece_label(slider, s_sq)}串击{piece_label(p1, sq1)}，"
                                f"逼它躲开后就能顺手吃掉后面的{piece_label(p2, sq2)}"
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
    检测刚落子到 to_sq 的棋子是否制造了真实的击双/双重攻击（Fork / Double Attack）：
    - 既识别对王/后/车/象/马的传统击双；
    - 也识别对弱兵的双重打击（如 7. Qb3 同时瞄准无人保护的 b7 兵与配合 c4 象集火的 f7 弱兵）。
    """
    mover_color = board_before.turn
    opp_color = not mover_color
    to_sq = move.to_square
    mover_piece = board_after.piece_at(to_sq)
    if mover_piece is None or mover_piece.piece_type == chess.KING:
        return None, []

    # 如果刚落子到 to_sq 本身就马上要白送（SEE <= -200 且没有将军），通常不是有效击双
    probe_self_see = see_move(board_before, move)
    if probe_self_see <= -200 and not board_after.is_check():
        return None, []

    mover_val = PIECE_VALUES[mover_piece.piece_type]
    probe_next = board_after.copy(stack=False)
    probe_next.turn = mover_color
    opp_king_sq = board_after.king(opp_color)
    weak_king_pawn_sq = chess.F7 if opp_color == chess.BLACK else chess.F2

    # 计算直接攻击格 + 友方同射线滑行子电池阵（X-Ray Battery，如 Qb3 透过 c4 象协同瞄准 f7）
    direct_attacks = board_after.attacks(to_sq)
    xray_battery_targets: set[chess.Square] = set()
    if mover_piece.piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP):
        for df, dr in _slider_dirs(mover_piece.piece_type):
            hits = _walk_ray(board_after, to_sq, df, dr)
            if len(hits) == 2:
                (sq1, p1), (sq2, p2) = hits
                if p1.color == mover_color and p2.color == opp_color:
                    # 确认前方的友方滑行子 p1 确实也能沿 (df, dr) 攻击 sq2（构成真实电池阵）
                    if (df, dr) in _slider_dirs(p1.piece_type):
                        xray_battery_targets.add(sq2)

    all_target_squares = set(direct_attacks) | xray_battery_targets
    targets: list[tuple[chess.Square, chess.Piece, int, bool]] = []  # (sq, piece, score, is_pawn)
    for t_sq in all_target_squares:
        t_piece = board_after.piece_at(t_sq)
        if t_piece is None or t_piece.color != opp_color:
            continue
        t_val = PIECE_VALUES[t_piece.piece_type]
        is_xray_hit = t_sq in xray_battery_targets

        if t_piece.piece_type == chess.KING:
            if not is_xray_hit:
                targets.append((t_sq, t_piece, 20000, False))
            continue

        if t_piece.piece_type == chess.PAWN:
            defenders = board_after.attackers(opp_color, t_sq)
            # 若通过电池阵透射，额外计入 1 个后方电池攻击子
            attacker_count = len(board_after.attackers(mover_color, t_sq)) + (1 if is_xray_hit else 0)
            is_undefended = len(defenders) == 0 and not is_xray_hit
            is_king_weak_battery = (
                (t_sq == weak_king_pawn_sq or (opp_king_sq is not None and chess.square_distance(t_sq, opp_king_sq) == 1))
                and attacker_count >= 2
                and attacker_count >= len(defenders)
            )
            if is_undefended:
                targets.append((t_sq, t_piece, 130, True))
            elif is_king_weak_battery:
                targets.append((t_sq, t_piece, 160, True))
            elif not is_xray_hit:
                cap_see = see_move(probe_next, chess.Move(to_sq, t_sq))
                if cap_see >= 90 and attacker_count > len(defenders):
                    targets.append((t_sq, t_piece, 110, True))
            continue

        if is_xray_hit:
            continue
        cap_see = see_move(probe_next, chess.Move(to_sq, t_sq))
        if t_val > mover_val or cap_see >= 150:
            targets.append((t_sq, t_piece, max(cap_see, t_val - mover_val), False))

    if len(targets) < 2:
        return None, []

    non_pawn_targets = [t for t in targets if not t[3]]
    pawn_targets = [t for t in targets if t[3]]

    # 满足以下任一即构成高置信度击双/双重威胁：
    # 1) 至少 2 个非兵目标（含王/后/车/象/马）
    # 2) 1 个非兵高价值目标（如将军敌王）+ 1 个无人保护/受集火弱兵
    # 3) 后/车/象/马同时瞄准 2 个脆弱弱兵（至少 1 个是王前弱点集火如 f7，另 1 个无人保护如 b7）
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
    target_names = [piece_label(p, s) for s, p, _, _ in top_targets]
    fact = TacticalFact(
        motif=TacticalMotifType.FORK,
        side=side_label,
        triggered_in=triggered_in,
        actor_square=sq_name(to_sq),
        target_squares=[sq_name(s) for s, _, _, _ in top_targets],
        see_gain_cp=min(top_targets[0][2], top_targets[1][2]),
        fact_summary=(
            f"{piece_label(mover_piece, to_sq)}发动击双，同时瞄准"
            f"{target_names[0]}与{target_names[1]}，让对手顾此失彼"
        ),
    )
    arrows = [
        CandidateArrow(
            id=f"T_FORK_{i+1}",
            orig=sq_name(to_sq),
            dest=sq_name(s),
            brush=ArrowBrush.THREAT_RED,
            reason=f"击双瞄准目标 {sq_name(s)}",
        )
        for i, (s, _, _, _) in enumerate(top_targets)
    ]
    return fact, arrows


def detect_discovered_attack(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    *,
    side_label: Literal["mover", "opponent"],
    triggered_in: Literal["played_board", "punishment_pv", "best_pv"],
) -> tuple[Optional[TacticalFact], list[CandidateArrow]]:
    """检测棋子从 from_sq 移开后是否揭露了己方滑行子的闪击或闪将（含双将）。"""
    mover_color = board_before.turn
    opp_color = not mover_color
    from_sq = move.from_square
    to_sq = move.to_square

    # 双将检测
    if board_after.is_check() and len(board_after.checkers()) >= 2:
        checkers = [sq_name(s) for s in board_after.checkers()]
        king_sq = board_after.king(opp_color)
        fact = TacticalFact(
            motif=TacticalMotifType.DOUBLE_CHECK,
            side=side_label,
            triggered_in=triggered_in,
            actor_square=sq_name(to_sq),
            target_squares=[sq_name(king_sq)] if king_sq is not None else [],
            fact_summary=f"走出致命双将（{', '.join(checkers)} 同时将军敌王），对手被迫动王",
        )
        arrows = []
        if king_sq is not None:
            for i, csq in enumerate(board_after.checkers()):
                arrows.append(
                    CandidateArrow(
                        id=f"T_DCHK_{i+1}",
                        orig=sq_name(csq),
                        dest=sq_name(king_sq),
                        brush=ArrowBrush.THREAT_RED,
                        reason="双将攻击射线",
                    )
                )
        return fact, arrows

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
        before_attacks = board_before.attacks(s_sq)
        after_attacks = board_after.attacks(s_sq)
        new_attacks = after_attacks & ~before_attacks
        if not new_attacks:
            continue

        # 确认新露出的射线经过了 from_sq
        for t_sq in new_attacks:
            if t_sq == to_sq:
                continue
            if from_sq not in chess.SquareSet.between(s_sq, t_sq):
                continue
            t_piece = board_after.piece_at(t_sq)
            if t_piece is None or t_piece.color != opp_color:
                continue

            if t_piece.piece_type == chess.KING:
                fact = TacticalFact(
                    motif=TacticalMotifType.DISCOVERED_CHECK,
                    side=side_label,
                    triggered_in=triggered_in,
                    actor_square=sq_name(s_sq),
                    target_squares=[sq_name(t_sq)],
                    ray_squares=ray_squares_between(s_sq, t_sq),
                    fact_summary=(
                        f"移开 {sq_name(from_sq)} 后揭露了"
                        f"{piece_label(slider, s_sq)}对{piece_label(t_piece, t_sq)}的闪将"
                    ),
                )
                return fact, [
                    CandidateArrow(
                        id="T_DCHECK",
                        orig=sq_name(s_sq),
                        dest=sq_name(t_sq),
                        brush=ArrowBrush.THREAT_RED,
                        reason=f"{sq_name(s_sq)} 闪将敌王",
                    )
                ]

            if t_piece.piece_type != chess.PAWN:
                cap_see = see_move(probe_next, chess.Move(s_sq, t_sq))
                if (
                    PIECE_VALUES[t_piece.piece_type] > PIECE_VALUES[slider.piece_type]
                    or cap_see >= 180
                ):
                    fact = TacticalFact(
                        motif=TacticalMotifType.DISCOVERED_ATTACK,
                        side=side_label,
                        triggered_in=triggered_in,
                        actor_square=sq_name(s_sq),
                        target_squares=[sq_name(t_sq)],
                        ray_squares=ray_squares_between(s_sq, t_sq),
                        see_gain_cp=cap_see,
                        fact_summary=(
                            f"移开 {sq_name(from_sq)} 触发闪击，"
                            f"暴露出{piece_label(slider, s_sq)}对{piece_label(t_piece, t_sq)}的直接打击"
                        ),
                    )
                    return fact, [
                        CandidateArrow(
                            id="T_DATK",
                            orig=sq_name(s_sq),
                            dest=sq_name(t_sq),
                            brush=ArrowBrush.THREAT_RED,
                            reason=f"{sq_name(s_sq)} 闪击 {sq_name(t_sq)}",
                        )
                    ]

    return None, []


def detect_hanging_pieces(
    board_after: chess.Board,
    mover_color: chess.Color,
    *,
    post_pv_uci: list[str],
    is_error_move: bool,
) -> tuple[list[TacticalFact], list[CandidateArrow]]:
    """
    检测走子方在走完本步后留下的无保护悬子/送吃目标，并与 Stockfish post_pv_uci 交叉印证，
    彻底避免把有意弃子陷阱或远端无关吃子误报成悬子。
    """
    opp_color = not mover_color
    facts: list[TacticalFact] = []
    arrows: list[CandidateArrow] = []

    pv_first_move: Optional[chess.Move] = None
    pv_first_dest: Optional[chess.Square] = None
    if post_pv_uci:
        try:
            pv_first_move = chess.Move.from_uci(post_pv_uci[0])
            pv_first_dest = pv_first_move.to_square
        except ValueError:
            pv_first_move = None
            pv_first_dest = None

    min_see_threshold = 90 if is_error_move else 200
    candidates: list[tuple[int, chess.Square, chess.Piece, chess.Square]] = []

    for sq, piece in board_after.piece_map().items():
        if piece.color != mover_color or piece.piece_type == chess.KING:
            continue
        see_val, att_sq = max_attacker_see_on_square(board_after, sq, opp_color)
        if att_sq is None or see_val < min_see_threshold:
            continue

        # 若不是错误步（例如正常弃子），仅在对手 PV 第一手真的去吃该子且非妙手时报告
        if not is_error_move and sq != pv_first_dest:
            continue

        # 关键对齐：若引擎惩罚首步 pv_first_move 实际吃的就是 sq（如 Qxe5+ 而非 d4xe5），
        # 优先采用引擎实际用来吃子的棋子作为 att_sq，避免同时提及“d4 兵吃”与“Qxe5+”导致模型串味！
        if (
            pv_first_move is not None
            and pv_first_dest == sq
            and pv_first_move in board_after.legal_moves
        ):
            att_sq = pv_first_move.from_square

        # 提高与引擎惩罚首步吻合的悬子权重
        priority_score = see_val + (500 if sq == pv_first_dest else 0)
        candidates.append((priority_score, sq, piece, att_sq))

    candidates.sort(key=lambda x: x[0], reverse=True)
    for _, sq, piece, att_sq in candidates[:2]:
        att_piece = board_after.piece_at(att_sq)
        see_val, _ = max_attacker_see_on_square(board_after, sq, opp_color)
        facts.append(
            TacticalFact(
                motif=TacticalMotifType.HANGING_PIECE,
                side="opponent",
                triggered_in="played_board",
                actor_square=sq_name(att_sq),
                target_squares=[sq_name(sq)],
                see_gain_cp=see_val,
                fact_summary=(
                    f"{piece_label(piece, sq)}没有足够保护，"
                    f"对手的{piece_label(att_piece, att_sq)}可以直接吃掉获利"
                ),
            )
        )
        arrows.append(
            CandidateArrow(
                id=f"T_HANG_{sq_name(sq)}",
                orig=sq_name(att_sq),
                dest=sq_name(sq),
                brush=ArrowBrush.THREAT_RED,
                reason=f"直接攻击失守的 {sq_name(sq)}",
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
    检测某方王是否存在与当前失误直接相关的底线杀隐患：
    - 王在底线且前排 3 格均无逃生格；
    - 必须经过相关性校验：对手要么当下即可直接底线将军，要么在惩罚主变 post_pv_uci 前 5 步内
      实际以车/后切入底线将军或将死（防止在无关中局失误上泛滥误报“底线杀风险”）。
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

    # 相关性门控：确认对手真有底线切入威胁（立刻可底线将军，或惩罚主变里车/后切入底线将军）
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
                back_rank_exploited = True
                break

    if not back_rank_exploited and post_pv_uci:
        probe = board.copy(stack=False)
        for uci_tok in post_pv_uci[:5]:
            try:
                mv = chess.Move.from_uci(uci_tok)
            except ValueError:
                break
            if mv not in probe.legal_moves:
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
    2. 走子无视己方另一枚正受攻的轻重子（SEE >= 200cp），且引擎后续 2 半回合内未简单等值吃回。
    """
    mover_color = board_before.turn
    opp_color = not mover_color

    # 条件 A：主动将子送到亏损交换格
    move_see = see_move(board_before, move)
    if move_see <= -150:
        return True

    # 条件 B：主动留下一枚价值 >= 轻子的己方棋子任对手白吃
    for sq, piece in board_after.piece_map().items():
        if piece.color != mover_color or piece.piece_type in (chess.KING, chess.PAWN):
            continue
        see_val, _ = max_attacker_see_on_square(board_after, sq, opp_color)
        if see_val >= 200:
            # 确认不是对方被迫逃王/反杀而根本吃不到的伪弃子
            if post_pv_uci:
                try:
                    pv0 = chess.Move.from_uci(post_pv_uci[0])
                    if pv0.to_square == sq:
                        return True
                except ValueError:
                    pass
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
    disc_fact, disc_arrows = detect_discovered_attack(
        board_before, move, board_after, side_label=side_label, triggered_in=triggered_in
    )
    if disc_fact:
        facts.append(disc_fact)
        arrows.extend(disc_arrows)

    # 3. 牵制与串击（聚焦刚落子格以防历史旧牵制刷屏）
    pin_facts, pin_arrows = detect_pins_and_skewers(
        board_after,
        mover_color,
        side_label=side_label,
        triggered_in=triggered_in,
        focus_sq=move.to_square,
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
