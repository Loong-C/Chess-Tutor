"""
常规步意图检测器（Move Intent Tagger）：
针对非终局着法运行确定性意图识别算法（含应将、升变、防御解围、易位、开放线、
预防性着法、前哨、冲兵破阵、出子与中心、残局通路兵/王关键格、兑子与调子），
输出带精确坐标与显著度分值的 IntentFact 与柔和蓝色候选箭头，根除 AI 套话与几何错误。
"""
from __future__ import annotations

from typing import Optional

import chess

from app.schemas.move_fact import (
    ArrowBrush,
    CandidateArrow,
    GamePhase,
    IntentFact,
    MoveIntentType,
)
from app.symbolic.board_diff import (
    PIECE_VALUES,
    PIECE_ZH,
    SIDE_ZH,
    best_capture_on_square,
    castling_rook_move,
    is_piece_capture_pin_legal,
    max_attacker_see_on_square,
    move_captured_square,
    piece_label,
    see_move,
    sq_name,
)
from app.symbolic.tactics_detector import detect_move_tactics

CORE_CENTER = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])
EXTENDED_CENTER = chess.SquareSet(
    [chess.C4, chess.D4, chess.E4, chess.F4, chess.C5, chess.D5, chess.E5, chess.F5]
)
LONG_DIAGONAL_A1_H8 = chess.SquareSet(
    [chess.A1, chess.B2, chess.C3, chess.D4, chess.E5, chess.F6, chess.G7, chess.H8]
)
LONG_DIAGONAL_H1_A8 = chess.SquareSet(
    [chess.H1, chess.G2, chess.F3, chess.E4, chess.D5, chess.C6, chess.B7, chess.A8]
)


def _detect_check_evasion(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    """当走子前己王正被将军时，最高优先级识别逃王、吃将军子或垫子应将。"""
    if not board_before.is_check():
        return [], []

    color = board_before.turn
    king_sq_before = board_before.king(color)
    checkers = sorted(list(board_before.checkers()))
    if king_sq_before is None or not checkers:
        return [], []

    from_sq = move.from_square
    to_sq = move.to_square
    moved_before = board_before.piece_at(from_sq)
    if moved_before is None:
        return [], []

    is_only_legal = board_before.legal_moves.count() == 1
    only_prefix = "唯一合法应将着法：" if is_only_legal else "应将处理："
    cap_sq = move_captured_square(board_before, move)

    # 1. 吃掉将军子
    if cap_sq is not None and cap_sq in checkers:
        chk_piece = board_before.piece_at(cap_sq)
        promo_note = f"并升变为{PIECE_ZH[move.promotion]}" if move.promotion else ""
        return (
            [
                IntentFact(
                    intent=MoveIntentType.CHECK_EVASION,
                    salience=0.94,
                    key_squares=[sq_name(from_sq), sq_name(cap_sq), sq_name(king_sq_before)],
                    fact_summary=(
                        f"{only_prefix}用{piece_label(moved_before, from_sq)}吃掉位于 {sq_name(cap_sq)} 的"
                        f"将军子（{piece_label(chk_piece, cap_sq)}）{promo_note}，直接解除将军"
                    ),
                )
            ],
            [
                CandidateArrow(
                    id="I_EVADE_CAP",
                    orig=sq_name(from_sq),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"吃掉 {sq_name(cap_sq)} 将军子解除将军",
                    relation="check_evasion",
                )
            ],
        )

    # 2. 逃王躲避将军
    if moved_before.piece_type == chess.KING:
        checker_names = "与".join(piece_label(board_before.piece_at(c), c) for c in checkers)
        return (
            [
                IntentFact(
                    intent=MoveIntentType.CHECK_EVASION,
                    salience=0.92,
                    key_squares=[sq_name(from_sq), sq_name(to_sq)] + [sq_name(c) for c in checkers],
                    fact_summary=(
                        f"{only_prefix}将王从 {sq_name(from_sq)} 移至安全的 {sq_name(to_sq)}，"
                        f"躲避{checker_names}的将军"
                    ),
                )
            ],
            [
                CandidateArrow(
                    id="I_EVADE_KING",
                    orig=sq_name(from_sq),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"逃王至 {sq_name(to_sq)} 解除将军",
                    relation="check_evasion",
                )
            ],
        )

    # 3. 垫子遮挡将军射线
    if len(checkers) == 1 and to_sq in chess.SquareSet.between(checkers[0], king_sq_before):
        chk_sq = checkers[0]
        chk_piece = board_before.piece_at(chk_sq)
        promo_note = f"（并升变为{PIECE_ZH[move.promotion]}）" if move.promotion else ""
        return (
            [
                IntentFact(
                    intent=MoveIntentType.CHECK_EVASION,
                    salience=0.93,
                    key_squares=[sq_name(from_sq), sq_name(to_sq), sq_name(chk_sq), sq_name(king_sq_before)],
                    fact_summary=(
                        f"{only_prefix}将{piece_label(moved_before, from_sq)}垫在 {sq_name(to_sq)} 格{promo_note}，"
                        f"挡住{piece_label(chk_piece, chk_sq)}对 {sq_name(king_sq_before)} 王的将军路线"
                    ),
                )
            ],
            [
                CandidateArrow(
                    id="I_EVADE_BLK",
                    orig=sq_name(from_sq),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"垫子在 {sq_name(to_sq)} 挡住将军",
                    relation="check_evasion",
                )
            ],
        )

    return [], []


def _detect_promotion(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    """明确保留升变前的兵身份与升变后的新棋子身份，避免把兵写成马/后。"""
    if not move.promotion:
        return [], []
    from_sq = move.from_square
    to_sq = move.to_square
    cap_sq = move_captured_square(board_before, move)
    cap_piece = board_before.piece_at(cap_sq) if cap_sq is not None else None
    promo_zh = PIECE_ZH[move.promotion]
    check_note = "并直接将军" if board_after.is_check() else ""
    if cap_piece is not None:
        summary = (
            f"{sq_name(from_sq)} 兵吃掉 {piece_label(cap_piece, cap_sq)} 并在 {sq_name(to_sq)} 格升变为{promo_zh}{check_note}"
        )
    else:
        summary = f"{sq_name(from_sq)} 兵成功抵达底线 {sq_name(to_sq)}，升变为{promo_zh}{check_note}"
    return (
        [
            IntentFact(
                intent=MoveIntentType.PROMOTION_THREAT,
                salience=0.90,
                key_squares=[sq_name(from_sq), sq_name(to_sq)],
                fact_summary=summary,
            )
        ],
        [
            CandidateArrow(
                id="I_PROMO",
                orig=sq_name(from_sq),
                dest=sq_name(to_sq),
                brush=ArrowBrush.INTENT_BLUE,
                reason=f"兵升变为{promo_zh}",
                relation="promotion",
            )
        ],
    )


def _detect_castling_and_connect_rooks(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    color = board_before.turn

    if board_before.is_castling(move):
        side_str = "王翼短易位（O-O）" if board_before.is_kingside_castling(move) else "后翼长易位（O-O-O）"
        rook_mv = castling_rook_move(board_before, move)
        key_sqs = [sq_name(move.from_square), sq_name(move.to_square)]
        if rook_mv is not None:
            key_sqs.extend([sq_name(rook_mv[0]), sq_name(rook_mv[1])])

        check_note = ""
        if board_after.is_check():
            opp_king = board_after.king(not color)
            checkers = sorted(list(board_after.checkers()))
            if checkers and opp_king is not None:
                c_sq = checkers[0]
                key_sqs.append(sq_name(opp_king))
                check_note = f"，同时 {piece_label(board_after.piece_at(c_sq), c_sq)} 直接将军敌王"
                arrows.append(
                    CandidateArrow(
                        id="I_CASTLE_CHK",
                        orig=sq_name(c_sq),
                        dest=sq_name(opp_king),
                        brush=ArrowBrush.THREAT_RED,
                        reason=f"易位后 {sq_name(c_sq)} 车直接将军",
                        relation="castling_check",
                    )
                )

        intents.append(
            IntentFact(
                intent=MoveIntentType.CASTLING_SAFETY,
                salience=0.86 if check_note else 0.84,
                key_squares=key_sqs,
                fact_summary=f"{SIDE_ZH[color]}完成{side_str}，将王移向侧翼并激活边车{check_note}",
            )
        )
        arrows.append(
            CandidateArrow(
                id="I_CASTLE",
                orig=sq_name(move.from_square),
                dest=sq_name(move.to_square),
                brush=ArrowBrush.INTENT_BLUE,
                reason="王车易位入堡",
                relation="castling",
            )
        )
        return intents, arrows

    # 检测是否首次贯通底线双车
    back_rank = 0 if color == chess.WHITE else 7
    rooks_after = [
        sq for sq in board_after.pieces(chess.ROOK, color) if chess.square_rank(sq) == back_rank
    ]
    if len(rooks_after) == 2:
        r1, r2 = rooks_after[0], rooks_after[1]
        connected_after = r2 in board_after.attacks(r1)
        rooks_before = [
            sq for sq in board_before.pieces(chess.ROOK, color) if chess.square_rank(sq) == back_rank
        ]
        connected_before = (
            len(rooks_before) == 2 and rooks_before[1] in board_before.attacks(rooks_before[0])
        )
        if connected_after and not connected_before:
            intents.append(
                IntentFact(
                    intent=MoveIntentType.CONNECT_ROOKS,
                    salience=0.72,
                    key_squares=[sq_name(r1), sq_name(r2), sq_name(move.to_square)],
                    fact_summary=(
                        f"清空底线后，{sq_name(r1)} 车与 {sq_name(r2)} 车实现双车贯通、互相呼应"
                    ),
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_CONN_R",
                    orig=sq_name(r1),
                    dest=sq_name(r2),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"贯通 {sq_name(r1)} 与 {sq_name(r2)} 双车",
                    relation="connect_rooks",
                )
            )

    return intents, arrows


def _detect_defend_or_evade(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    """
    严格区分 4 种解围机制：
    1. 吃掉进攻子（含吃过路兵）；
    2. 真实垫子（落子格严格位于滑行攻击子与目标格之间的射线上）；
    3. 新增直接保护（目标格在落子后的攻击掩码中，且忽略无关将军后威胁确实下降）；
    4. 带将抢先手（仅借将军争取一拍，绝不编造“挡在进攻路线上”或画伪保护箭头！）。
    """
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    color = board_before.turn
    opp = not color
    from_sq = move.from_square
    to_sq = move.to_square
    moved_before = board_before.piece_at(from_sq)
    moved_after = board_after.piece_at(to_sq)
    if moved_before is None or moved_after is None:
        return intents, arrows

    # 走前已被将军时，由 _detect_check_evasion 专门归因，避免把吃将军车写成“撤至安全格”
    if board_before.is_check():
        return intents, arrows

    # 升变由 _detect_promotion 专门描述，避免改写走前兵身份为升变后的马/后
    if move.promotion:
        return intents, arrows

    # 情况 A：主动撤离受威胁棋子（检查走后安全度时忽略带将遮蔽，确保真安全）
    see_before_self, att_sq = max_attacker_see_on_square(
        board_before, from_sq, opp, ignore_unrelated_check=True
    )
    if see_before_self >= 90 and att_sq is not None:
        see_after_self, _ = max_attacker_see_on_square(
            board_after, to_sq, opp, ignore_unrelated_check=True
        )
        if see_after_self <= 0:
            att_piece = board_before.piece_at(att_sq)
            intents.append(
                IntentFact(
                    intent=MoveIntentType.DEFEND_THREATENED,
                    salience=0.86,
                    key_squares=[sq_name(from_sq), sq_name(to_sq), sq_name(att_sq)],
                    fact_summary=(
                        f"及时将受{piece_label(att_piece, att_sq)}威胁的"
                        f"{PIECE_ZH[moved_before.piece_type]}从 {sq_name(from_sq)} 撤至安全的 {sq_name(to_sq)}"
                    ),
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_EVADE",
                    orig=sq_name(from_sq),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"安全撤离受攻的 {sq_name(from_sq)}",
                    relation="evade",
                )
            )
            return intents, arrows

    # 情况 B：为己方另一个正受攻的棋子解围（吃进攻子 / 真实垫子 / 新增保护 / 带将抢拍）
    cap_sq = move_captured_square(board_before, move)
    for sq, piece in board_before.piece_map().items():
        if piece.color != color or sq == from_sq or piece.piece_type == chess.KING:
            continue
        see_b, att_sq_b = max_attacker_see_on_square(
            board_before, sq, opp, ignore_unrelated_check=True
        )
        if see_b < 90 or att_sq_b is None:
            continue

        # 关键：检查“忽略己方刚给的将军”时，对手对 sq 的实质威胁是否真的被解除！
        see_a_geom, _ = max_attacker_see_on_square(
            board_after, sq, opp, ignore_unrelated_check=True
        )
        geom_resolved = (see_a_geom < see_b - 50 and see_a_geom <= 50)
        directly_defends = is_piece_capture_pin_legal(board_after, to_sq, sq, color)

        # 机制 1：吃掉原本进攻 sq 的敌子（含吃过路兵）
        if cap_sq == att_sq_b and geom_resolved:
            if directly_defends:
                summary = f"反吃消除位于 {sq_name(att_sq_b)} 的进攻子，同时直接保护了{piece_label(piece, sq)}"
                arrow_orig, arrow_dest = sq_name(to_sq), sq_name(sq)
                arrow_reason = f"{sq_name(to_sq)} 保护受攻的 {sq_name(sq)}"
            else:
                summary = f"反吃消除位于 {sq_name(att_sq_b)} 的进攻子，从而解除了对{piece_label(piece, sq)}的威胁"
                arrow_orig, arrow_dest = sq_name(from_sq), sq_name(to_sq)
                arrow_reason = f"吃掉 {sq_name(att_sq_b)} 进攻子，解除对 {sq_name(sq)} 的威胁"
            intents.append(
                IntentFact(
                    intent=MoveIntentType.DEFEND_THREATENED,
                    salience=0.80,
                    key_squares=[sq_name(from_sq), sq_name(to_sq), sq_name(sq)],
                    fact_summary=summary,
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_DEF",
                    orig=arrow_orig,
                    dest=arrow_dest,
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=arrow_reason,
                    relation="defend",
                )
            )
            break

        # 机制 2：真实垫子——仅当原攻击子是滑行子且 to_sq 严格落在 att_sq_b 与 sq 之间的射线上
        att_piece_b = board_before.piece_at(att_sq_b)
        is_true_interpose = (
            geom_resolved
            and att_piece_b is not None
            and att_piece_b.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN)
            and to_sq in chess.SquareSet.between(att_sq_b, sq)
        )
        if is_true_interpose:
            intents.append(
                IntentFact(
                    intent=MoveIntentType.DEFEND_THREATENED,
                    salience=0.85,
                    key_squares=[sq_name(to_sq), sq_name(sq), sq_name(att_sq_b)],
                    fact_summary=(
                        f"{piece_label(moved_after, to_sq)}挡在对手的进攻路线上，护住了{piece_label(piece, sq)}"
                        f"（隔断了 {sq_name(att_sq_b)} 的射线）"
                    ),
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_DEF",
                    orig=sq_name(from_sq),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"{sq_name(to_sq)} 挡住 {sq_name(att_sq_b)} 进攻路线护住 {sq_name(sq)}",
                    relation="interpose",
                )
            )
            break

        # 机制 3：新增直接保护（几何上确实攻击/看护 sq，且忽略将军后威胁实质下降）
        if geom_resolved and directly_defends:
            intents.append(
                IntentFact(
                    intent=MoveIntentType.DEFEND_THREATENED,
                    salience=0.85,
                    key_squares=[sq_name(to_sq), sq_name(sq), sq_name(att_sq_b)],
                    fact_summary=(
                        f"{piece_label(moved_after, to_sq)}落位后新增保护，看住了{piece_label(piece, sq)}"
                        f"（化解了 {sq_name(att_sq_b)} 的威胁）"
                    ),
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_DEF",
                    orig=sq_name(to_sq),
                    dest=sq_name(sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"{sq_name(to_sq)} 保护受攻的 {sq_name(sq)}",
                    relation="defend",
                )
            )
            break

        # 机制 4：带将抢先手（未吃进攻子、未垫线、未直接保护，只是先将军逼对手应将争取一拍）
        if board_after.is_check() and not geom_resolved and best_capture_on_square(board_after, sq, opp)[0] <= 50:
            opp_king = board_after.king(opp)
            checkers = sorted(list(board_after.checkers()))
            chk_orig = sq_name(checkers[0]) if checkers else sq_name(to_sq)
            intents.append(
                IntentFact(
                    intent=MoveIntentType.DEFEND_THREATENED,
                    salience=0.76,
                    key_squares=[sq_name(from_sq), sq_name(to_sq), sq_name(sq), sq_name(att_sq_b)],
                    fact_summary=(
                        f"带将抢到一拍先手（逼对手优先应将，暂时延缓 {sq_name(att_sq_b)} 对{piece_label(piece, sq)}的攻击）"
                    ),
                )
            )
            if opp_king is not None:
                arrows.append(
                    CandidateArrow(
                        id="I_CHK_TEMPO",
                        orig=chk_orig,
                        dest=sq_name(opp_king),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"带将抢先手，暂时缓解 {sq_name(sq)} 压力",
                        relation="check_tempo",
                    )
                )
            break

    return intents, arrows


def _detect_open_file_and_long_diagonal(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    color = board_before.turn
    opp = not color
    to_sq = move.to_square
    piece = board_after.piece_at(to_sq)
    if piece is None:
        return intents, arrows

    # 1. 车/后抢占开放线、半开放线或七横线（严格依据走后攻击掩码，绝不穿子画线！）
    if piece.piece_type in (chess.ROOK, chess.QUEEN):
        f_before = chess.square_file(move.from_square)
        f_after = chess.square_file(to_sq)
        r_after = chess.square_rank(to_sq)
        seventh_rank = 6 if color == chess.WHITE else 1

        if (
            piece.piece_type == chess.ROOK
            and r_after == seventh_rank
            and chess.square_rank(move.from_square) != seventh_rank
        ):
            pawn_targets = board_after.attacks(to_sq) & board_after.pieces(chess.PAWN, opp) & chess.BB_RANKS[seventh_rank]
            target_note = "，横向攻击 " + "、".join(map(sq_name, pawn_targets)) + " 兵" if pawn_targets else ""
            intents.append(
                IntentFact(
                    intent=MoveIntentType.SEIZE_OPEN_FILE,
                    salience=0.84,
                    key_squares=[sq_name(to_sq), *map(sq_name, pawn_targets)],
                    fact_summary=f"{piece_label(piece, to_sq)}侵入敌阵七横线{target_note}",
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_7TH",
                    orig=sq_name(move.from_square),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason="车侵入七横线",
                    relation="seventh_rank",
                )
            )
            return intents, arrows

        if f_after != f_before:
            file_mask = chess.BB_FILES[f_after]
            my_pawns_on_file = bool(int(board_after.pieces(chess.PAWN, color)) & file_mask)
            opp_pawns_on_file = [
                sq
                for sq in board_after.pieces(chess.PAWN, opp)
                if chess.square_file(sq) == f_after
            ]
            file_letter = chess.FILE_NAMES[f_after]
            file_attacks = board_after.attacks(to_sq) & chess.SquareSet(file_mask)
            # 朝敌方方向的无阻挡可达格
            forward_attacks = [
                s
                for s in file_attacks
                if (chess.square_rank(s) > r_after if color == chess.WHITE else chess.square_rank(s) < r_after)
            ]

            if not my_pawns_on_file and not opp_pawns_on_file:
                if forward_attacks:
                    furthest_sq = (
                        max(forward_attacks, key=chess.square_rank)
                        if color == chess.WHITE
                        else min(forward_attacks, key=chess.square_rank)
                    )
                    # 若最远可达格上是己方棋子，箭头停在己方棋子之前或仅画走子轨迹
                    blocker = board_after.piece_at(furthest_sq)
                    if blocker is not None and blocker.color == color:
                        # 回退一格到空位，或退回到走子轨迹
                        step = -1 if color == chess.WHITE else 1
                        prev_rank = chess.square_rank(furthest_sq) + step
                        if prev_rank != r_after and 0 <= prev_rank < 8:
                            furthest_sq = chess.square(f_after, prev_rank)
                        else:
                            furthest_sq = to_sq
                else:
                    furthest_sq = to_sq

                intents.append(
                    IntentFact(
                        intent=MoveIntentType.SEIZE_OPEN_FILE,
                        salience=0.79,
                        key_squares=(
                            [sq_name(to_sq), sq_name(furthest_sq)]
                            if furthest_sq != to_sq
                            else [sq_name(move.from_square), sq_name(to_sq)]
                        ),
                        fact_summary=(
                            f"{piece_label(piece, to_sq)}调至完全开放的 {file_letter} 线，抢占纵线控制权与渗透通道"
                        ),
                    )
                )
                if furthest_sq != to_sq:
                    arrows.append(
                        CandidateArrow(
                            id="I_OPENFILE",
                            orig=sq_name(to_sq),
                            dest=sq_name(furthest_sq),
                            brush=ArrowBrush.INTENT_BLUE,
                            reason=f"沿开放的 {file_letter} 线施压",
                            relation="open_file",
                        )
                    )
                else:
                    arrows.append(
                        CandidateArrow(
                            id="I_OPENFILE",
                            orig=sq_name(move.from_square),
                            dest=sq_name(to_sq),
                            brush=ArrowBrush.INTENT_BLUE,
                            reason=f"调至开放的 {file_letter} 线",
                            relation="open_file_entry",
                        )
                    )
            elif not my_pawns_on_file and opp_pawns_on_file:
                target_pawn = min(
                    opp_pawns_on_file,
                    key=lambda s: abs(chess.square_rank(s) - r_after),
                )
                # 严格验证攻击掩码是否直达 target_pawn，绝不隔着阻挡子宣称正面施压！
                directly_hits_pawn = target_pawn in file_attacks
                if directly_hits_pawn:
                    intents.append(
                        IntentFact(
                            intent=MoveIntentType.SEIZE_OPEN_FILE,
                            salience=0.74,
                            key_squares=[sq_name(to_sq), sq_name(target_pawn)],
                            fact_summary=(
                                f"{piece_label(piece, to_sq)}抢占半开放的 {file_letter} 线，"
                                f"正面施压敌方 {sq_name(target_pawn)} 兵"
                            ),
                        )
                    )
                    arrows.append(
                        CandidateArrow(
                            id="I_SEMIOPEN",
                            orig=sq_name(to_sq),
                            dest=sq_name(target_pawn),
                            brush=ArrowBrush.INTENT_BLUE,
                            reason=f"沿半开放 {file_letter} 线施压 {sq_name(target_pawn)}",
                            relation="semi_open_file",
                        )
                    )
                else:
                    # 纵线被中途棋子阻挡：只报告位置事实（进入半开放线），不画隔子直攻箭头
                    intents.append(
                        IntentFact(
                            intent=MoveIntentType.SEIZE_OPEN_FILE,
                            salience=0.68,
                            key_squares=[sq_name(move.from_square), sq_name(to_sq)],
                            fact_summary=(
                                f"{piece_label(piece, to_sq)}进入半开放的 {file_letter} 线，先占领纵线为后续腾空线路施压做准备"
                            ),
                        )
                    )
                    arrows.append(
                        CandidateArrow(
                            id="I_SEMIOPEN",
                            orig=sq_name(move.from_square),
                            dest=sq_name(to_sq),
                            brush=ArrowBrush.INTENT_BLUE,
                            reason=f"调至半开放 {file_letter} 线",
                            relation="semi_open_file_entry",
                        )
                    )

    # 2. 象占据长斜线 / 侧翼堡垒象（Fianchetto）
    if piece.piece_type == chess.BISHOP:
        on_long = (to_sq in LONG_DIAGONAL_A1_H8) or (to_sq in LONG_DIAGONAL_H1_A8)
        was_on_long = (move.from_square in LONG_DIAGONAL_A1_H8) or (
            move.from_square in LONG_DIAGONAL_H1_A8
        )
        if on_long and not was_on_long and len(board_after.attacks(to_sq)) >= 4:
            diag_set = (
                LONG_DIAGONAL_A1_H8 if to_sq in LONG_DIAGONAL_A1_H8 else LONG_DIAGONAL_H1_A8
            )
            diag_attacks = board_after.attacks(to_sq) & diag_set
            furthest = max(
                diag_attacks,
                key=lambda s: abs(chess.square_file(s) - chess.square_file(to_sq)),
            )
            intents.append(
                IntentFact(
                    intent=MoveIntentType.LONG_DIAGONAL,
                    salience=0.73,
                    key_squares=[sq_name(to_sq), sq_name(furthest)],
                    fact_summary=(
                        f"{piece_label(piece, to_sq)}落位长斜线，遥控中心并辐射至 {sq_name(furthest)} 一带"
                    ),
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_DIAG",
                    orig=sq_name(to_sq),
                    dest=sq_name(furthest),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason="占据长斜线控制",
                    relation="long_diagonal",
                )
            )

    return intents, arrows


def _detect_prophylaxis(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    """
    检测两类高价值预防性着法：
    1. 限制对手马/象的真实威胁跳点（禁止在走前或走后已被将军的盘面上强行翻转行棋方！）；
    2. 王翼/后翼透气格（Luft）防底线杀。
    """
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    color = board_before.turn
    opp = not color
    to_sq = move.to_square
    piece = board_after.piece_at(to_sq)
    if piece is None or piece.piece_type != chess.PAWN:
        return intents, arrows

    # 1. 预防性封锁跳点：仅当走前己方未被将军时才可构造“如果不走这步、对手怎么跳”的探针
    if not board_before.is_check() and not board_after.is_check():
        new_pawn_attacks = board_after.attacks(to_sq)
        probe_before_opp = board_before.copy(stack=False)
        probe_before_opp.turn = opp
        probe_after_opp = board_after.copy(stack=False)
        probe_after_opp.turn = opp
        prev_checkers = set(probe_before_opp.checkers())

        for ctrl_sq in new_pawn_attacks:
            r = chess.square_rank(ctrl_sq)
            if color == chess.WHITE and r not in (2, 3, 4):
                continue
            if color == chess.BLACK and r not in (5, 4, 3):
                continue

            for enemy_sq in probe_before_opp.attackers(opp, ctrl_sq):
                enemy_piece = probe_before_opp.piece_at(enemy_sq)
                if enemy_piece is None or enemy_piece.piece_type not in (chess.KNIGHT, chess.BISHOP):
                    continue
                jump_move = chess.Move(enemy_sq, ctrl_sq)
                if jump_move not in probe_before_opp.legal_moves:
                    continue
                see_b = see_move(probe_before_opp, jump_move)
                see_a = see_move(probe_after_opp, jump_move)
                if not (see_b >= -50 and see_a <= -180):
                    continue

                b_after_jump = probe_before_opp.copy(stack=False)
                b_after_jump.push(jump_move)
                jump_tactics, _ = detect_move_tactics(
                    probe_before_opp,
                    jump_move,
                    b_after_jump,
                    side_label="opponent",
                    triggered_in="punishment_pv",
                )
                # 必须是该跳子本身或新揭露射线造成的新将军，绝不把旧将军算作新威胁
                new_checkers = set(b_after_jump.checkers()) - prev_checkers
                gives_new_check = bool(new_checkers) and (
                    ctrl_sq in new_checkers
                    or any(
                        enemy_sq in chess.SquareSet.between(c, b_after_jump.king(color))
                        for c in new_checkers
                        if b_after_jump.king(color) is not None
                    )
                )
                supported_by_opp_pawn = bool(
                    b_after_jump.attackers(opp, ctrl_sq) & b_after_jump.pieces(chess.PAWN, opp)
                )
                attacks_valuable = False
                for atk_sq in b_after_jump.attacks(ctrl_sq):
                    ap = b_after_jump.piece_at(atk_sq)
                    if ap is None or ap.color != color or ap.piece_type == chess.PAWN:
                        continue
                    if PIECE_VALUES[ap.piece_type] > PIECE_VALUES[enemy_piece.piece_type]:
                        attacks_valuable = True
                        break
                    if not b_after_jump.attackers(color, atk_sq):
                        attacks_valuable = True
                        break

                if not (jump_tactics or gives_new_check or supported_by_opp_pawn or attacks_valuable):
                    continue

                threat_reason = (
                    "牵制或战术打击"
                    if jump_tactics
                    else (
                        "将军骚扰"
                        if gives_new_check
                        else ("进驻前哨格" if supported_by_opp_pawn else "骚扰己方关键棋子")
                    )
                )
                restrict_salience = 0.82 if (jump_tactics or gives_new_check) else 0.70
                intents.append(
                    IntentFact(
                        intent=MoveIntentType.PROPHYLAXIS_RESTRICT,
                        salience=restrict_salience,
                        key_squares=[sq_name(to_sq), sq_name(ctrl_sq), sq_name(enemy_sq)],
                        fact_summary=(
                            f"挺兵 {sq_name(to_sq)} 控制 {sq_name(ctrl_sq)} 格，"
                            f"提前防住对手的{piece_label(enemy_piece, enemy_sq)}跳到 {sq_name(ctrl_sq)} 发起{threat_reason}"
                        ),
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_RESTRICT",
                        orig=sq_name(to_sq),
                        dest=sq_name(ctrl_sq),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"控制并封锁 {sq_name(ctrl_sq)} 跳点",
                        relation="prophylaxis",
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_BLK_JUMP",
                        orig=sq_name(enemy_sq),
                        dest=sq_name(ctrl_sq),
                        brush=ArrowBrush.WARN_AMBER,
                        reason="被提前防住的对手进攻路线",
                        relation="prophylaxis_blocked",
                    )
                )
                break
            if intents:
                break

    # 2. 王翼/后翼透气格（Luft）防底线杀
    king_sq = board_after.king(color)
    back_rank = 0 if color == chess.WHITE else 7
    front_rank = 1 if color == chess.WHITE else 6
    step_dist = abs(chess.square_rank(to_sq) - chess.square_rank(move.from_square))
    castled_files = (0, 1, 2, 6, 7)
    if (
        king_sq is not None
        and chess.square_rank(king_sq) == back_rank
        and chess.square_file(king_sq) in castled_files
        and chess.square_rank(move.from_square) == front_rank
        and step_dist == 1
        and abs(chess.square_file(move.from_square) - chess.square_file(king_sq)) <= 1
        and (board_after.pieces(chess.ROOK, opp) | board_after.pieces(chess.QUEEN, opp))
    ):
        had_escape_before = False
        for df in (-1, 0, 1):
            nf = chess.square_file(king_sq) + df
            if 0 <= nf < 8:
                fsq = chess.square(nf, front_rank)
                if board_before.piece_at(fsq) is None and not board_before.is_attacked_by(opp, fsq):
                    had_escape_before = True
        if not had_escape_before and not board_after.is_attacked_by(opp, move.from_square):
            intents.append(
                IntentFact(
                    intent=MoveIntentType.PROPHYLAXIS_LUFT,
                    salience=0.66,
                    key_squares=[sq_name(king_sq), sq_name(move.from_square), sq_name(to_sq)],
                    fact_summary=(
                        f"挺兵 {sq_name(to_sq)} 为底线 {sq_name(king_sq)} 王预留了 {sq_name(move.from_square)} 透气格，"
                        f"预防中残局潜在底线杀隐患"
                    ),
                )
            )
            if not arrows:
                arrows.append(
                    CandidateArrow(
                        id="I_LUFT",
                        orig=sq_name(king_sq),
                        dest=sq_name(move.from_square),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"为王腾出 {sq_name(move.from_square)} 透气格",
                        relation="luft",
                    )
                )

    return intents, arrows


def _detect_outpost(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    color = board_before.turn
    opp = not color
    to_sq = move.to_square
    piece = board_after.piece_at(to_sq)
    if piece is None or piece.piece_type not in (chess.KNIGHT, chess.BISHOP):
        return [], []

    r = chess.square_rank(to_sq)
    if color == chess.WHITE and r not in (3, 4, 5):
        return [], []
    if color == chess.BLACK and r not in (4, 3, 2):
        return [], []

    defending_pawns = board_after.attackers(color, to_sq) & board_after.pieces(chess.PAWN, color)
    defending_pawns = [s for s in defending_pawns if is_piece_capture_pin_legal(board_after, s, to_sq, color)]
    if not defending_pawns:
        return [], []

    f = chess.square_file(to_sq)
    for adj_f in (f - 1, f + 1):
        if not (0 <= adj_f < 8):
            continue
        for opp_pawn_sq in board_after.pieces(chess.PAWN, opp):
            if chess.square_file(opp_pawn_sq) != adj_f:
                continue
            pr = chess.square_rank(opp_pawn_sq)
            if (color == chess.WHITE and pr > r) or (color == chess.BLACK and pr < r):
                return [], []

    pawn_sq = next(iter(defending_pawns))
    return (
        [
            IntentFact(
                intent=MoveIntentType.OUTPOST_OCCUPATION,
                salience=0.80,
                key_squares=[sq_name(to_sq), sq_name(pawn_sq)],
                fact_summary=(
                    f"{piece_label(piece, to_sq)}牢牢占据前哨强点，受己方 {sq_name(pawn_sq)} 兵稳固支撑且无法被敌兵驱赶"
                ),
            )
        ],
        [
            CandidateArrow(
                id="I_OUTPOST",
                orig=sq_name(move.from_square),
                dest=sq_name(to_sq),
                brush=ArrowBrush.INTENT_BLUE,
                reason=f"进驻 {sq_name(to_sq)} 前哨格",
                relation="outpost",
            ),
            CandidateArrow(
                id="I_OUTPOST_P",
                orig=sq_name(pawn_sq),
                dest=sq_name(to_sq),
                brush=ArrowBrush.INTENT_BLUE,
                reason=f"{sq_name(pawn_sq)} 兵支撑前哨",
                relation="outpost_support",
            ),
        ],
    )


def _detect_pawn_break_or_space(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    color = board_before.turn
    opp = not color
    to_sq = move.to_square
    piece = board_after.piece_at(to_sq)
    if piece is None or piece.piece_type != chess.PAWN or board_before.is_capture(move):
        return [], []

    probe_self = board_after.copy(stack=False)
    probe_self.turn = color

    # 1. 推进兵驱赶敌方轻重子（必须遵守绝对牵制：受钉兵不能斜吃，无法构成有效驱赶！）
    for t_sq in board_after.attacks(to_sq):
        if not is_piece_capture_pin_legal(probe_self, to_sq, t_sq, color):
            continue
        tp = board_after.piece_at(t_sq)
        if tp is not None and tp.color == opp and tp.piece_type in (
            chess.KNIGHT,
            chess.BISHOP,
            chess.ROOK,
            chess.QUEEN,
        ):
            return (
                [
                    IntentFact(
                        intent=MoveIntentType.PAWN_BREAK_OR_SPACE,
                        salience=0.77,
                        key_squares=[sq_name(to_sq), sq_name(t_sq)],
                        fact_summary=(
                            f"推进 {sq_name(to_sq)} 兵顺势驱赶对手的{piece_label(tp, t_sq)}，同时为己方赢得活动空间"
                        ),
                    )
                ],
                [
                    CandidateArrow(
                        id="I_SPACE",
                        orig=sq_name(to_sq),
                        dest=sq_name(t_sq),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"冲兵驱赶 {sq_name(t_sq)}",
                        relation="pawn_drive",
                    )
                ],
            )

    # 2. 冲兵破阵挑战敌方兵链（同样需满足绝对牵制合法性）
    for t_sq in board_after.attacks(to_sq):
        if not is_piece_capture_pin_legal(probe_self, to_sq, t_sq, color):
            continue
        tp = board_after.piece_at(t_sq)
        if tp is not None and tp.color == opp and tp.piece_type == chess.PAWN:
            r = chess.square_rank(to_sq)
            if (color == chess.WHITE and r >= 3) or (color == chess.BLACK and r <= 4):
                return (
                    [
                        IntentFact(
                            intent=MoveIntentType.PAWN_BREAK_OR_SPACE,
                            salience=0.75,
                            key_squares=[sq_name(to_sq), sq_name(t_sq)],
                            fact_summary=(
                                f"冲起 {sq_name(to_sq)} 兵主动挑战敌方 {sq_name(t_sq)} 兵链，制造兵形张力以打开线路"
                            ),
                        )
                    ],
                    [
                        CandidateArrow(
                            id="I_BREAK",
                            orig=sq_name(to_sq),
                            dest=sq_name(t_sq),
                            brush=ArrowBrush.INTENT_BLUE,
                            reason=f"冲兵冲击 {sq_name(t_sq)} 兵链",
                            relation="pawn_break",
                        )
                    ],
                )

    return [], []


def _detect_development_and_center(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    phase: GamePhase,
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    color = board_before.turn
    from_sq = move.from_square
    to_sq = move.to_square
    piece = board_after.piece_at(to_sq)
    if piece is None:
        return intents, arrows

    # 1. 开局轻子首次离开底线展开
    home_rank = 0 if color == chess.WHITE else 7
    if (
        piece.piece_type in (chess.KNIGHT, chess.BISHOP)
        and chess.square_rank(from_sq) == home_rank
        and chess.square_rank(to_sq) != home_rank
    ):
        center_hits = [sq_name(s) for s in (board_after.attacks(to_sq) & CORE_CENTER)]
        center_note = f"并直接控制中心 {'/'.join(center_hits)} 格" if center_hits else "加快出子节奏"
        intents.append(
            IntentFact(
                intent=MoveIntentType.OPENING_DEVELOPMENT,
                salience=0.68 if phase == GamePhase.OPENING else 0.56,
                key_squares=[sq_name(from_sq), sq_name(to_sq)] + center_hits,
                fact_summary=f"自然出动{piece_label(piece, to_sq)}离开底线，{center_note}",
            )
        )
        arrows.append(
            CandidateArrow(
                id="I_DEV",
                orig=sq_name(from_sq),
                dest=sq_name(to_sq),
                brush=ArrowBrush.INTENT_BLUE,
                reason=f"出动{PIECE_ZH[piece.piece_type]}至 {sq_name(to_sq)}",
                relation="development",
            )
        )
        if center_hits:
            arrows.append(
                CandidateArrow(
                    id="I_DEV_C",
                    orig=sq_name(to_sq),
                    dest=center_hits[0],
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"瞄准中心格 {center_hits[0]}",
                    relation="center_control",
                )
            )
        return intents, arrows

    # 2. 步兵支撑中心格：严格用 probe_self.legal_moves 验证“下一手具体冲兵”合法性，
    #    彻底消除 1. c4 生成三格冲兵 d2-d5 的几何硬伤！
    if piece.piece_type == chess.PAWN and to_sq not in CORE_CENTER:
        supported_centers = board_after.attacks(to_sq) & CORE_CENTER
        probe_self = board_after.copy(stack=False)
        probe_self.turn = color
        for c_sq in supported_centers:
            cf = chess.square_file(c_sq)
            home_pawn_rank = 1 if color == chess.WHITE else 6
            step1_rank = 2 if color == chess.WHITE else 5
            candidate_sources = [
                chess.square(cf, home_pawn_rank),
                chess.square(cf, step1_rank),
            ]
            legal_source: Optional[chess.Square] = None
            for src_sq in candidate_sources:
                if src_sq == c_sq:
                    continue
                if board_after.piece_at(src_sq) != chess.Piece(chess.PAWN, color):
                    continue
                if is_piece_capture_pin_legal(board_after, to_sq, c_sq, color) and chess.Move(src_sq, c_sq) in probe_self.legal_moves:
                    legal_source = src_sq
                    break

            if legal_source is not None:
                intents.append(
                    IntentFact(
                        intent=MoveIntentType.CENTER_CONTROL,
                        salience=0.83,
                        key_squares=[sq_name(to_sq), sq_name(c_sq), sq_name(legal_source)],
                        fact_summary=(
                            f"挺兵 {sq_name(to_sq)} 提前支撑核心中心 {sq_name(c_sq)} 格，"
                            f"为下一步推进 {sq_name(legal_source)}-{sq_name(c_sq)} 抢占中心打好基础"
                        ),
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_PREP_CTR",
                        orig=sq_name(to_sq),
                        dest=sq_name(c_sq),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"{sq_name(to_sq)} 兵支撑中心格 {sq_name(c_sq)}",
                        relation="center_support",
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_PLAN_PUSH",
                        orig=sq_name(legal_source),
                        dest=sq_name(c_sq),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"为下一步冲兵 {sq_name(c_sq)} 铺路",
                        relation="center_push_plan",
                    )
                )
                return intents, arrows

    # 3. 核心中心格控制权提升或直接占据中心
    if to_sq in CORE_CENTER:
        intents.append(
            IntentFact(
                intent=MoveIntentType.CENTER_CONTROL,
                salience=0.67,
                key_squares=[sq_name(to_sq)],
                fact_summary=f"{piece_label(piece, to_sq)}直接进驻核心中心格 {sq_name(to_sq)}，争夺棋盘中腹主动权",
            )
        )
        arrows.append(
            CandidateArrow(
                id="I_CTR_OCC",
                orig=sq_name(from_sq),
                dest=sq_name(to_sq),
                brush=ArrowBrush.INTENT_BLUE,
                reason=f"占据中心格 {sq_name(to_sq)}",
                relation="center_occupy",
            )
        )
    else:
        ctrl_before = len(board_before.attacks(from_sq) & CORE_CENTER)
        ctrl_after_set = board_after.attacks(to_sq) & CORE_CENTER
        if len(ctrl_after_set) > ctrl_before:
            c_sq = next(iter(ctrl_after_set))
            intents.append(
                IntentFact(
                    intent=MoveIntentType.CENTER_CONTROL,
                    salience=0.66 if piece.piece_type == chess.PAWN else 0.58,
                    key_squares=[sq_name(to_sq), sq_name(c_sq)],
                    fact_summary=f"{piece_label(piece, to_sq)}加强对核心中心 {sq_name(c_sq)} 格的火力控制",
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_CTR",
                    orig=sq_name(to_sq),
                    dest=sq_name(c_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"强化控制中心格 {sq_name(c_sq)}",
                    relation="center_control",
                )
            )

    return intents, arrows


def _is_passed_pawn(board: chess.Board, sq: chess.Square, color: chess.Color) -> bool:
    """判定 color 在 sq 处的兵是否为通路兵（相邻与同列前方无敌兵阻挡）。"""
    opp = not color
    f = chess.square_file(sq)
    r = chess.square_rank(sq)
    for opp_p in board.pieces(chess.PAWN, opp):
        pf = chess.square_file(opp_p)
        pr = chess.square_rank(opp_p)
        if abs(pf - f) <= 1:
            if (color == chess.WHITE and pr > r) or (color == chess.BLACK and pr < r):
                return False
    return True


def _pawn_key_squares(pawn_sq: chess.Square, color: chess.Color) -> set[chess.Square]:
    """计算简单王兵残局中非边兵的关键格集合（白方 2~4 线为前 2 格三列，5~6 线为前 1~2 格三列）。"""
    f = chess.square_file(pawn_sq)
    r = chess.square_rank(pawn_sq)
    if f in (0, 7):
        return set()
    keys: set[chess.Square] = set()
    if color == chess.WHITE:
        target_ranks = [r + 2] if r <= 3 else [r + 1, r + 2]
    else:
        target_ranks = [r - 2] if r >= 4 else [r - 1, r - 2]
    for tr in target_ranks:
        if 0 <= tr < 8:
            for df in (-1, 0, 1):
                nf = f + df
                if 0 <= nf < 8:
                    keys.add(chess.square(nf, tr))
    return keys


def _detect_endgame_intents(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    phase: GamePhase,
    post_pv_uci: list[str],
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    """
    残局专项棋理识别：
    1. 通路兵推进与升变赛跑（含剩余步数及 PV 验证的先手升变带将）；
    2. 残局王激活与王兵残局关键格抢占（如 e4 兵下 Kf6 抵达关键格）。
    """
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    color = board_before.turn
    opp = not color
    from_sq = move.from_square
    to_sq = move.to_square
    piece = board_after.piece_at(to_sq)
    if piece is None or board_before.is_check():
        return intents, arrows

    # 1. 通路兵推进 / 升变赛跑
    if piece.piece_type == chess.PAWN and _is_passed_pawn(board_after, to_sq, color):
        r = chess.square_rank(to_sq)
        steps_left = (7 - r) if color == chess.WHITE else r
        promo_sq = chess.square(chess.square_file(to_sq), 7 if color == chess.WHITE else 0)
        if phase == GamePhase.ENDGAME or steps_left <= 2:
            # 检查对手是否也有通路兵形成升变赛跑
            opp_passed = [
                s for s in board_after.pieces(chess.PAWN, opp) if _is_passed_pawn(board_after, s, opp)
            ]
            # 结合验证后的 post_pv_uci 判断是否立即先手升变（及是否带将）
            pv_promotes_first = False
            pv_promo_with_check = False
            if len(post_pv_uci) >= 2:
                probe = board_after.copy(stack=False)
                try:
                    m0 = chess.Move.from_uci(post_pv_uci[0])
                    m1 = chess.Move.from_uci(post_pv_uci[1])
                    if m0 in probe.legal_moves:
                        probe.push(m0)
                        if m1 in probe.legal_moves and m1.from_square == to_sq and m1.promotion:
                            pv_promotes_first = not m0.promotion
                            pv_promo_with_check = probe.gives_check(m1)
                except ValueError:
                    pass

            race_note = ""
            if opp_passed and pv_promotes_first:
                race_note = (
                    "，在通路兵赛跑中抢先一步升变且带将"
                    if pv_promo_with_check
                    else "，在通路兵升变赛跑中抢占先机"
                )
            elif pv_promo_with_check:
                race_note = "，主变中随后升变并带将"
            elif opp_passed:
                race_note = "，加速参与双方通路兵赛跑"

            sal = 0.89 if (steps_left == 1 or pv_promotes_first) else 0.81
            intents.append(
                IntentFact(
                    intent=MoveIntentType.PASSED_PAWN_ADVANCE,
                    salience=sal,
                    key_squares=[sq_name(from_sq), sq_name(to_sq), sq_name(promo_sq)],
                    fact_summary=(
                        f"推进通路兵至 {sq_name(to_sq)}（距底线升变仅差 {steps_left} 步）{race_note}"
                    ),
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_PASSER",
                    orig=sq_name(from_sq),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"推进通路兵至 {sq_name(to_sq)}",
                    relation="passed_pawn",
                )
            )
            if steps_left == 1 and board_after.piece_at(promo_sq) is None:
                arrows.append(
                    CandidateArrow(
                        id="I_PASSER_P",
                        orig=sq_name(to_sq),
                        dest=sq_name(promo_sq),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"瞄准 {sq_name(promo_sq)} 升变格",
                        relation="promotion_square",
                    )
                )
            return intents, arrows

    # 2. 残局王抢占己方兵的关键格 / 积极中心化
    if piece.piece_type == chess.KING and phase == GamePhase.ENDGAME and not board_before.is_castling(move):
        bare_pawn_ending = not (board_after.occupied & ~(board_after.kings | board_after.pawns))
        my_pawns = list(board_after.pieces(chess.PAWN, color)) if bare_pawn_ending else []
        for psq in my_pawns:
            key_sqs = _pawn_key_squares(psq, color)
            if to_sq in key_sqs and from_sq not in key_sqs:
                intents.append(
                    IntentFact(
                        intent=MoveIntentType.ENDGAME_KING_ACTIVITY,
                        salience=0.84,
                        key_squares=[sq_name(from_sq), sq_name(to_sq), sq_name(psq)],
                        fact_summary=(
                            f"残局激活国王抵达 {sq_name(psq)} 兵的关键格 {sq_name(to_sq)}，"
                            f"支援该兵向升变格推进"
                        ),
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_KING_KEY",
                        orig=sq_name(from_sq),
                        dest=sq_name(to_sq),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"抢占 {sq_name(psq)} 兵的关键格 {sq_name(to_sq)}",
                        relation="endgame_key_square",
                    )
                )
                return intents, arrows

        # 通用残局王中心化（向棋盘中心靠近）
        dist_before = min(chess.square_distance(from_sq, c) for c in CORE_CENTER)
        dist_after = min(chess.square_distance(to_sq, c) for c in CORE_CENTER)
        if dist_after < dist_before:
            intents.append(
                IntentFact(
                    intent=MoveIntentType.ENDGAME_KING_ACTIVITY,
                    salience=0.68,
                    key_squares=[sq_name(from_sq), sq_name(to_sq)],
                    fact_summary=f"残局积极出动国王至 {sq_name(to_sq)} 向中心靠拢，主动争夺空间与兵线控制",
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_KING_ACT",
                    orig=sq_name(from_sq),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"残局激活国王至 {sq_name(to_sq)}",
                    relation="endgame_king",
                )
            )

    return intents, arrows


def _detect_exchange_or_maneuver(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    post_pv_uci: list[str],
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    """兜底高精度意图检测：1. 有利兑子简化（含吃过路兵）；2. 结合 post_pv_uci[1] 识别两步调子计划。"""
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    to_sq = move.to_square
    moved_before = board_before.piece_at(move.from_square)
    piece_after = board_after.piece_at(to_sq)
    if moved_before is None or piece_after is None:
        return intents, arrows

    # 1. 等值兑子 / 吃子简化（正确处理吃过路兵的受害格）
    if board_before.is_capture(move):
        cap_sq = move_captured_square(board_before, move)
        captured = board_before.piece_at(cap_sq) if cap_sq is not None else None
        if captured is not None and cap_sq is not None:
            can_recapture = any(board_after.generate_legal_captures(to_mask=chess.BB_SQUARES[to_sq]))
            if board_before.is_en_passant(move):
                summary = (
                    f"走 {board_before.san(move)} 吃过路兵移除对手位于 {sq_name(cap_sq)} 的兵，改变中心与兵形结构"
                )
                reason = f"吃过路兵移除 {sq_name(cap_sq)} 敌兵"
            elif not can_recapture:
                summary = f"{piece_label(moved_before, move.from_square)}吃掉{piece_label(captured, cap_sq)}，对手无法立即回吃"
                reason = f"吃掉 {sq_name(cap_sq)} 的敌子"
            else:
                summary = (
                    f"以 {PIECE_ZH[moved_before.piece_type]} 兑掉对手位于 {sq_name(cap_sq)} 的"
                    f"{PIECE_ZH[captured.piece_type]}，简化局部接触并调整子力结构"
                )
                reason = f"在 {sq_name(cap_sq)} 发起兑子"
            intents.append(
                IntentFact(
                    intent=MoveIntentType.FAVORABLE_EXCHANGE if can_recapture else MoveIntentType.CAPTURE,
                    salience=0.64,
                    key_squares=[sq_name(move.from_square), sq_name(to_sq), sq_name(cap_sq)],
                    fact_summary=summary,
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_EXCH",
                    orig=sq_name(move.from_square),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=reason,
                    relation="exchange" if can_recapture else "capture",
                )
            )
            return intents, arrows

    # 2. 基于引擎后续 PV 预测两步调子路径（排除即将升变的兵，避免把冲兵升变讲成“调子中转”）
    if len(post_pv_uci) >= 2 and piece_after.piece_type != chess.PAWN:
        try:
            reply = chess.Move.from_uci(post_pv_uci[0])
            next_self_move = chess.Move.from_uci(post_pv_uci[1])
            future = board_after.copy(stack=False)
            if future.is_legal(reply):
                future.push(reply)
            if (future.turn == board_before.turn and not future.is_game_over() and future.is_legal(next_self_move)
                    and next_self_move.from_square == to_sq and next_self_move.to_square != move.from_square):
                dest2 = next_self_move.to_square
                intents.append(
                    IntentFact(
                        intent=MoveIntentType.MANEUVER_REPOSITION,
                        salience=0.71,
                        key_squares=[sq_name(move.from_square), sq_name(to_sq), sq_name(dest2)],
                        fact_summary=(
                            f"将{PIECE_ZH[moved_before.piece_type]}从 {sq_name(move.from_square)} 调往 {sq_name(to_sq)} 中转，"
                            f"主变中下一次走到 {sq_name(dest2)} 格"
                        ),
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_MAN1",
                        orig=sq_name(move.from_square),
                        dest=sq_name(to_sq),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason="调子第一阶段",
                        relation="maneuver",
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_MAN2",
                        orig=sq_name(to_sq),
                        dest=sq_name(dest2),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"计划下一步转进 {sq_name(dest2)}",
                        relation="maneuver_plan",
                        ply_offset=1,
                    )
                )
                return intents, arrows
        except ValueError:
            pass

    # 3. 活性提升 / 通用位置调整
    mob_before = len(board_before.attacks(move.from_square))
    mob_after = len(board_after.attacks(to_sq))
    mob_note = (
        f"把活动范围从 {mob_before} 格扩大到 {mob_after} 格"
        if mob_after > mob_before
        else "把棋子调整到更顺手的位置，方便下一步配合"
    )
    intents.append(
        IntentFact(
            intent=MoveIntentType.MANEUVER_REPOSITION,
            salience=0.38,
            key_squares=[sq_name(move.from_square), sq_name(to_sq)],
            fact_summary=f"调整{PIECE_ZH[moved_before.piece_type]}从 {sq_name(move.from_square)} 至 {sq_name(to_sq)}，{mob_note}",
        )
    )
    arrows.append(
        CandidateArrow(
            id="I_REPOS",
            orig=sq_name(move.from_square),
            dest=sq_name(to_sq),
            brush=ArrowBrush.INTENT_BLUE,
            reason=f"调子至 {sq_name(to_sq)}",
            relation="reposition",
        )
    )
    return intents, arrows


def tag_move_intents(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    *,
    phase: GamePhase,
    post_pv_uci: Optional[list[str]] = None,
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    """并行运行常规步意图检测器，按显著度排序返回候选意图与柔和蓝色箭头。"""
    all_intents: list[IntentFact] = []
    all_arrows: list[CandidateArrow] = []

    detectors = [
        _detect_check_evasion(board_before, move, board_after),
        _detect_promotion(board_before, move, board_after),
        _detect_defend_or_evade(board_before, move, board_after),
        _detect_castling_and_connect_rooks(board_before, move, board_after),
        _detect_endgame_intents(board_before, move, board_after, phase, post_pv_uci or []),
        _detect_open_file_and_long_diagonal(board_before, move, board_after),
        _detect_prophylaxis(board_before, move, board_after),
        _detect_outpost(board_before, move, board_after),
        _detect_pawn_break_or_space(board_before, move, board_after),
        _detect_development_and_center(board_before, move, board_after, phase),
    ]
    for ins, arrs in detectors:
        all_intents.extend(ins)
        all_arrows.extend(arrs)

    top_salience = max((i.salience for i in all_intents), default=0.0)
    if top_salience < 0.65:
        ex_ins, ex_arrs = _detect_exchange_or_maneuver(
            board_before, move, board_after, post_pv_uci or []
        )
        all_intents.extend(ex_ins)
        all_arrows.extend(ex_arrs)

    all_intents.sort(key=lambda x: x.salience, reverse=True)
    return all_intents, all_arrows
