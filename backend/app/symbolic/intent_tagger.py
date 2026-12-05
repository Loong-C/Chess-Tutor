"""
常规步意图检测器（Move Intent Tagger）：
针对非失误的平淡过渡步/开局步，运行 9 类确定性意图识别算法，
输出带精确坐标与显著度分值的 IntentFact 与柔和蓝色候选箭头，根除 AI 套话。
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
    max_attacker_see_on_square,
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


def _detect_castling_and_connect_rooks(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    color = board_before.turn

    if board_before.is_castling(move):
        side_str = "王翼短易位（O-O）" if board_before.is_kingside_castling(move) else "后翼长易位（O-O-O）"
        intents.append(
            IntentFact(
                intent=MoveIntentType.CASTLING_SAFETY,
                salience=0.84,
                key_squares=[sq_name(move.from_square), sq_name(move.to_square)],
                fact_summary=f"{SIDE_ZH[color]}完成{side_str}，将王转入安全堡垒并激活边车参与中局战斗",
            )
        )
        arrows.append(
            CandidateArrow(
                id="I_CASTLE",
                orig=sq_name(move.from_square),
                dest=sq_name(move.to_square),
                brush=ArrowBrush.INTENT_BLUE,
                reason="王车易位入堡",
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
                )
            )

    return intents, arrows


def _detect_defend_or_evade(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    color = board_before.turn
    opp = not color
    from_sq = move.from_square
    to_sq = move.to_square
    moved_piece = board_after.piece_at(to_sq)

    # 情况 A：主动撤离受威胁棋子
    see_before_self, att_sq = max_attacker_see_on_square(board_before, from_sq, opp)
    if see_before_self >= 90 and moved_piece is not None:
        see_after_self, _ = max_attacker_see_on_square(board_after, to_sq, opp)
        if see_after_self <= 0:
            att_piece = board_before.piece_at(att_sq) if att_sq is not None else None
            intents.append(
                IntentFact(
                    intent=MoveIntentType.DEFEND_THREATENED,
                    salience=0.86,
                    key_squares=[sq_name(from_sq), sq_name(to_sq)],
                    fact_summary=(
                        f"及时将受{piece_label(att_piece, att_sq) if att_sq is not None else '敌子'}威胁的"
                        f"{PIECE_ZH[moved_piece.piece_type]}从 {sq_name(from_sq)} 撤至安全的 {sq_name(to_sq)}"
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
                )
            )
            return intents, arrows

    # 情况 B：为己方另一个正受攻的棋子提供直接保护或垫子解围
    for sq, piece in board_before.piece_map().items():
        if piece.color != color or sq == from_sq or piece.piece_type == chess.KING:
            continue
        see_b, att_sq_b = max_attacker_see_on_square(board_before, sq, opp)
        if see_b < 90:
            continue
        see_a, _ = max_attacker_see_on_square(board_after, sq, opp)
        if see_a < see_b - 50 and see_a <= 50:
            directly_defends = sq in board_after.attacks(to_sq)
            if att_sq_b == to_sq and board_before.is_capture(move):
                # 仅当落子后的棋子几何上确实攻击/看护目标格 sq（如 13...Rxd7 车在 7 线看住 e7 后）时才算“同时保护”，
                # 否则（如 12. Rxc3 车在 c3 吃掉威胁 d1 后的黑马）只表示“吃掉进攻子解围”，绝不画 c3->d1 伪保护箭头！
                if directly_defends:
                    summary = (
                        f"反吃消除位于 {sq_name(to_sq)} 的进攻子，同时直接保护了{piece_label(piece, sq)}"
                    )
                    arrow_orig, arrow_dest = sq_name(to_sq), sq_name(sq)
                    arrow_reason = f"{sq_name(to_sq)} 保护受攻的 {sq_name(sq)}"
                else:
                    summary = (
                        f"反吃消除位于 {sq_name(to_sq)} 的进攻子，从而解除了对{piece_label(piece, sq)}的威胁"
                    )
                    arrow_orig, arrow_dest = sq_name(from_sq), sq_name(to_sq)
                    arrow_reason = f"吃掉 {sq_name(to_sq)} 进攻子，解除对 {sq_name(sq)} 的威胁"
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
                    )
                )
            else:
                action_word = "新增保护，看住了" if directly_defends else "挡在对手的进攻路线上，护住了"
                intents.append(
                    IntentFact(
                        intent=MoveIntentType.DEFEND_THREATENED,
                        salience=0.85,
                        key_squares=[sq_name(to_sq), sq_name(sq)],
                        fact_summary=(
                            f"{piece_label(moved_piece, to_sq)}落位后"
                            f"{action_word}{piece_label(piece, sq)}（化解了 {sq_name(att_sq_b) if att_sq_b is not None else '敌方'} 的威胁）"
                        ),
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_DEF",
                        orig=sq_name(to_sq),
                        dest=sq_name(sq),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=(
                            f"{sq_name(to_sq)} 保护受攻的 {sq_name(sq)}"
                            if directly_defends
                            else f"{sq_name(to_sq)} 挡住攻击路线护住 {sq_name(sq)}"
                        ),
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

    # 1. 车/后抢占开放线、半开放线或七横线
    if piece.piece_type in (chess.ROOK, chess.QUEEN):
        f_before = chess.square_file(move.from_square)
        f_after = chess.square_file(to_sq)
        r_after = chess.square_rank(to_sq)
        seventh_rank = 6 if color == chess.WHITE else 1

        if piece.piece_type == chess.ROOK and r_after == seventh_rank and chess.square_rank(move.from_square) != seventh_rank:
            intents.append(
                IntentFact(
                    intent=MoveIntentType.SEIZE_OPEN_FILE,
                    salience=0.84,
                    key_squares=[sq_name(to_sq)],
                    fact_summary=f"{piece_label(piece, to_sq)}强行侵入敌阵七横线，压制对手底线并瞄准横向弱兵",
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_7TH",
                    orig=sq_name(move.from_square),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason="车侵入七横线",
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
            if not my_pawns_on_file and not opp_pawns_on_file:
                target_rank = 6 if color == chess.WHITE else 1
                dest_sq = chess.square(f_after, target_rank)
                intents.append(
                    IntentFact(
                        intent=MoveIntentType.SEIZE_OPEN_FILE,
                        salience=0.79,
                        key_squares=[sq_name(to_sq), sq_name(dest_sq)],
                        fact_summary=(
                            f"{piece_label(piece, to_sq)}调至完全开放的 {file_letter} 线，抢占纵线控制权与渗透通道"
                        ),
                    )
                )
                if dest_sq != to_sq:
                    arrows.append(
                        CandidateArrow(
                            id="I_OPENFILE",
                            orig=sq_name(to_sq),
                            dest=sq_name(dest_sq),
                            brush=ArrowBrush.INTENT_BLUE,
                            reason=f"沿开放的 {file_letter} 线施压",
                        )
                    )
            elif not my_pawns_on_file and opp_pawns_on_file:
                # 选离我方最近的敌兵
                target_pawn = min(
                    opp_pawns_on_file,
                    key=lambda s: abs(chess.square_rank(s) - chess.square_rank(to_sq)),
                )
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
                )
            )

    return intents, arrows


def _detect_prophylaxis(
    board_before: chess.Board, move: chess.Move, board_after: chess.Board
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    """检测两类高价值预防性着法：1. 限制对手轻子跳点/牵制格（如 h3 防 Bg4）；2. 王翼透气防底线杀。"""
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    color = board_before.turn
    opp = not color
    to_sq = move.to_square
    piece = board_after.piece_at(to_sq)
    if piece is None or piece.piece_type != chess.PAWN:
        return intents, arrows

    # 1. 预防性封锁对手马/象的“真实威胁跳点”（必须构成将军/牵制/击双/打子或受兵支撑的前哨，
    #    避免把 4. c3 误判为“防毫无威胁的 Bc5->b4”）
    new_pawn_attacks = board_after.attacks(to_sq)
    probe_before_opp = board_before.copy(stack=False)
    probe_before_opp.turn = opp
    probe_after_opp = board_after.copy(stack=False)
    probe_after_opp.turn = opp

    for ctrl_sq in new_pawn_attacks:
        # 聚焦敌方可能入侵我方半场的格（白方 3~5 线 / 黑方 6~4 线）
        r = chess.square_rank(ctrl_sq)
        if color == chess.WHITE and r not in (2, 3, 4):
            continue
        if color == chess.BLACK and r not in (5, 4, 3):
            continue

        # 寻找走子前可安全跳入 ctrl_sq 且确实会造成实质麻烦的敌方马或象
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

            # 模拟敌子走入 ctrl_sq，验证它是否真的造成实质威胁（将军/牵制/击双/打子/受兵支撑前哨）
            b_after_jump = probe_before_opp.copy(stack=False)
            b_after_jump.push(jump_move)
            jump_tactics, _ = detect_move_tactics(
                probe_before_opp,
                jump_move,
                b_after_jump,
                side_label="opponent",
                triggered_in="punishment_pv",
            )
            gives_check = b_after_jump.is_check()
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

            if not (jump_tactics or gives_check or supported_by_opp_pawn or attacks_valuable):
                continue

            threat_reason = (
                "牵制或战术打击"
                if jump_tactics
                else (
                    "将军骚扰"
                    if gives_check
                    else ("进驻前哨格" if supported_by_opp_pawn else "骚扰己方关键棋子")
                )
            )
            restrict_salience = 0.82 if (jump_tactics or gives_check) else 0.70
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
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_BLK_JUMP",
                    orig=sq_name(enemy_sq),
                    dest=sq_name(ctrl_sq),
                    brush=ArrowBrush.WARN_AMBER,
                    reason="被提前防住的对手进攻路线",
                )
            )
            break
        if intents:
            break

    # 2. 王翼/后翼透气格（Luft）防底线杀：仅针对已易位至翼侧的王（排除初始 e1/e8），且为前排兵单步推进 1 格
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
        # 检查走子前王在二线无安全逃生格，走子后因移开此兵获得透气格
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

    # 需有己方兵保护
    defending_pawns = board_after.attackers(color, to_sq) & board_after.pieces(chess.PAWN, color)
    if not defending_pawns:
        return [], []

    # 相邻列前方不能存在可推进驱赶的敌兵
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
            ),
            CandidateArrow(
                id="I_OUTPOST_P",
                orig=sq_name(pawn_sq),
                dest=sq_name(to_sq),
                brush=ArrowBrush.INTENT_BLUE,
                reason=f"{sq_name(pawn_sq)} 兵支撑前哨",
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

    # 1. 推进兵驱赶敌方轻重子
    for t_sq in board_after.attacks(to_sq):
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
                    )
                ],
            )

    # 2. 冲兵破阵挑战敌方兵链（非开局前 2 步纯常规出兵）
    for t_sq in board_after.attacks(to_sq):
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
                )
            )
        return intents, arrows

    # 2. 步兵支撑中心格，为下一步中心兵推进（如 4. c3 准备 d2-d4，或 c6 准备 d7-d5）蓄力
    if piece.piece_type == chess.PAWN and to_sq not in CORE_CENTER:
        supported_centers = board_after.attacks(to_sq) & CORE_CENTER
        for c_sq in supported_centers:
            cf = chess.square_file(c_sq)
            home_pawn_rank = 1 if color == chess.WHITE else 6
            step1_rank = 2 if color == chess.WHITE else 5
            home_sq = chess.square(cf, home_pawn_rank)
            step1_sq = chess.square(cf, step1_rank)
            has_ready_center_pawn = (
                (board_after.piece_at(home_sq) == chess.Piece(chess.PAWN, color) and board_after.piece_at(c_sq) is None)
                or (board_after.piece_at(step1_sq) == chess.Piece(chess.PAWN, color) and board_after.piece_at(c_sq) is None)
            )
            if has_ready_center_pawn:
                source_p_sq = (
                    home_sq
                    if board_after.piece_at(home_sq) == chess.Piece(chess.PAWN, color)
                    else step1_sq
                )
                intents.append(
                    IntentFact(
                        intent=MoveIntentType.CENTER_CONTROL,
                        salience=0.83,
                        key_squares=[sq_name(to_sq), sq_name(c_sq), sq_name(source_p_sq)],
                        fact_summary=(
                            f"挺兵 {sq_name(to_sq)} 提前支撑核心中心 {sq_name(c_sq)} 格，"
                            f"为下一步推进 {sq_name(source_p_sq)}-{sq_name(c_sq)} 抢占中心打好基础"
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
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_PLAN_PUSH",
                        orig=sq_name(source_p_sq),
                        dest=sq_name(c_sq),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"为下一步冲兵 {sq_name(c_sq)} 铺路",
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
                    salience=0.58,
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
                )
            )

    return intents, arrows


def _detect_exchange_or_maneuver(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    post_pv_uci: list[str],
) -> tuple[list[IntentFact], list[CandidateArrow]]:
    """兜底高精度意图检测：1. 有利兑子简化；2. 结合 post_pv_uci[1] 识别两步调子计划（如 Nbd2->Nf1->Ng3）。"""
    intents: list[IntentFact] = []
    arrows: list[CandidateArrow] = []
    to_sq = move.to_square
    piece = board_after.piece_at(to_sq)
    if piece is None:
        return intents, arrows

    # 1. 等值兑子 / 简化
    if board_before.is_capture(move):
        captured = board_before.piece_at(to_sq)
        if captured is not None:
            intents.append(
                IntentFact(
                    intent=MoveIntentType.FAVORABLE_EXCHANGE,
                    salience=0.64,
                    key_squares=[sq_name(move.from_square), sq_name(to_sq)],
                    fact_summary=(
                        f"以 {PIECE_ZH[piece.piece_type]} 兑掉对手位于 {sq_name(to_sq)} 的"
                        f"{PIECE_ZH[captured.piece_type]}，简化局部接触并调整子力结构"
                    ),
                )
            )
            arrows.append(
                CandidateArrow(
                    id="I_EXCH",
                    orig=sq_name(move.from_square),
                    dest=sq_name(to_sq),
                    brush=ArrowBrush.INTENT_BLUE,
                    reason=f"在 {sq_name(to_sq)} 发起兑子",
                )
            )
            return intents, arrows

    # 2. 基于引擎后续 PV 预测两步调子路径（post_pv_uci[0] 是对手回应，post_pv_uci[1] 是我方下一手）
    if len(post_pv_uci) >= 2:
        try:
            next_self_move = chess.Move.from_uci(post_pv_uci[1])
            if next_self_move.from_square == to_sq and next_self_move.to_square != move.from_square:
                dest2 = next_self_move.to_square
                intents.append(
                    IntentFact(
                        intent=MoveIntentType.MANEUVER_REPOSITION,
                        salience=0.71,
                        key_squares=[sq_name(move.from_square), sq_name(to_sq), sq_name(dest2)],
                        fact_summary=(
                            f"将{PIECE_ZH[piece.piece_type]}从 {sq_name(move.from_square)} 调往 {sq_name(to_sq)} 中转，"
                            f"为下一步跃向更活跃的 {sq_name(dest2)} 格铺路"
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
                    )
                )
                arrows.append(
                    CandidateArrow(
                        id="I_MAN2",
                        orig=sq_name(to_sq),
                        dest=sq_name(dest2),
                        brush=ArrowBrush.INTENT_BLUE,
                        reason=f"计划下一步转进 {sq_name(dest2)}",
                    )
                )
                return intents, arrows
        except ValueError:
            pass

    # 3. 活性提升 / 通用位置调整（带明确起止格与辐射格变化）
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
            fact_summary=f"调整{PIECE_ZH[piece.piece_type]}从 {sq_name(move.from_square)} 至 {sq_name(to_sq)}，{mob_note}",
        )
    )
    arrows.append(
        CandidateArrow(
            id="I_REPOS",
            orig=sq_name(move.from_square),
            dest=sq_name(to_sq),
            brush=ArrowBrush.INTENT_BLUE,
            reason=f"调子至 {sq_name(to_sq)}",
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
        _detect_defend_or_evade(board_before, move, board_after),
        _detect_castling_and_connect_rooks(board_before, move, board_after),
        _detect_open_file_and_long_diagonal(board_before, move, board_after),
        _detect_prophylaxis(board_before, move, board_after),
        _detect_outpost(board_before, move, board_after),
        _detect_pawn_break_or_space(board_before, move, board_after),
        _detect_development_and_center(board_before, move, board_after, phase),
    ]
    for ins, arrs in detectors:
        all_intents.extend(ins)
        all_arrows.extend(arrs)

    # 若高置信度意图为空（最高 < 0.65），运行兑子与基于后续 PV 的两步调子检测器
    top_salience = max((i.salience for i in all_intents), default=0.0)
    if top_salience < 0.65:
        ex_ins, ex_arrs = _detect_exchange_or_maneuver(
            board_before, move, board_after, post_pv_uci or []
        )
        all_intents.extend(ex_ins)
        all_arrows.extend(ex_arrs)

    all_intents.sort(key=lambda x: x.salience, reverse=True)
    return all_intents, all_arrows
