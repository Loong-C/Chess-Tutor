"""基础盘面差分器与 X-Ray / 绝对牵制 / 升变 / 过路兵感知的静态交换评估（SEE）。"""
from __future__ import annotations

from typing import Optional

import chess

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 310,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

PIECE_ZH: dict[chess.PieceType, str] = {
    chess.PAWN: "兵",
    chess.KNIGHT: "马",
    chess.BISHOP: "象",
    chess.ROOK: "车",
    chess.QUEEN: "后",
    chess.KING: "王",
}

SIDE_ZH: dict[chess.Color, str] = {
    chess.WHITE: "白方",
    chess.BLACK: "黑方",
}


def sq_name(sq: chess.Square) -> str:
    return chess.square_name(sq)


def piece_label(piece: Optional[chess.Piece], sq: chess.Square) -> str:
    if piece is None:
        return sq_name(sq)
    side = "白" if piece.color == chess.WHITE else "黑"
    return f"{sq_name(sq)} {side}{PIECE_ZH[piece.piece_type]}"


def move_captured_square(board: chess.Board, move: chess.Move) -> Optional[chess.Square]:
    """返回 move 在 board 上实际吃掉的受害棋子所在格（正确处理吃过路兵）。"""
    if not bool(move) or move == chess.Move.null():
        return None
    if board.is_en_passant(move):
        return chess.square(
            chess.square_file(move.to_square),
            chess.square_rank(move.from_square),
        )
    if board.piece_at(move.to_square) is not None and not board.is_castling(move):
        return move.to_square
    return None


def castling_rook_move(
    board_before: chess.Board, move: chess.Move
) -> Optional[tuple[chess.Square, chess.Square]]:
    """若 move 为王车易位，返回 (车起始格, 车落点格)。"""
    if not bool(move) or move == chess.Move.null() or not board_before.is_castling(move):
        return None
    color = board_before.turn
    rank = 0 if color == chess.WHITE else 7
    is_kingside = board_before.is_kingside_castling(move)
    rook_to = chess.square(5 if is_kingside else 3, rank)

    # 兼容标准国际象棋与 Chess960：先查标准角格，再查同侧易位车
    std_from = chess.square(7 if is_kingside else 0, rank)
    if board_before.piece_at(std_from) == chess.Piece(chess.ROOK, color):
        return std_from, rook_to

    king_file = chess.square_file(move.from_square)
    for sq in board_before.pieces(chess.ROOK, color):
        if chess.square_rank(sq) != rank:
            continue
        f = chess.square_file(sq)
        if (is_kingside and f > king_file) or (not is_kingside and f < king_file):
            return sq, rook_to
    return None


def move_vacated_squares(board_before: chess.Board, move: chess.Move) -> list[chess.Square]:
    """返回本步腾空的所有格子（含吃过路兵被移走的受害兵格、易位车的起始格）。"""
    if not bool(move) or move == chess.Move.null():
        return []
    vacated: list[chess.Square] = [move.from_square]
    if board_before.is_en_passant(move):
        ep_sq = move_captured_square(board_before, move)
        if ep_sq is not None and ep_sq not in vacated:
            vacated.append(ep_sq)
    rook_mv = castling_rook_move(board_before, move)
    if rook_mv is not None and rook_mv[0] not in vacated:
        vacated.append(rook_mv[0])
    return vacated


def move_occupied_squares(board_before: chess.Board, move: chess.Move) -> list[chess.Square]:
    """返回本步己方新落位的所有格子（易位包含王和车两格）。"""
    if not bool(move) or move == chess.Move.null():
        return []
    occupied: list[chess.Square] = [move.to_square]
    rook_mv = castling_rook_move(board_before, move)
    if rook_mv is not None and rook_mv[1] not in occupied:
        occupied.append(rook_mv[1])
    return occupied


def _king_can_capture_safely(
    board: chess.Board, king_sq: chess.Square, target_sq: chess.Square, color: chess.Color
) -> bool:
    """检查 color 的王从 king_sq 吃向 target_sq 后，目标格是否仍受敌方几何攻击（含敌方受钉子）。"""
    b_tmp = board.copy(stack=False)
    b_tmp.remove_piece_at(king_sq)
    b_tmp.set_piece_at(target_sq, chess.Piece(chess.KING, color))
    return not b_tmp.is_attacked_by(not color, target_sq)


def is_piece_capture_pin_legal(
    board: chess.Board, att_sq: chess.Square, target_sq: chess.Square, color: chess.Color
) -> bool:
    """
    区分几何攻击与可执行吃子：
    - 非王棋子：若受绝对牵制，仅当目标格 target_sq 位于牵制射线上（如沿钉线反吃牵制子）时才可执行；
    - 王：目标格不能被敌方任何棋子（包括敌方受钉棋子）看守。
    """
    piece = board.piece_at(att_sq)
    if piece is None or piece.color != color:
        return False
    if target_sq not in board.attacks(att_sq):
        return False
    if piece.piece_type == chess.KING:
        return _king_can_capture_safely(board, att_sq, target_sq, color)
    return target_sq in board.pin(color, att_sq)


def _capture_value(board: chess.Board, move: chess.Move) -> int:
    victim = move_captured_square(board, move)
    captured = board.piece_type_at(victim) if victim is not None else None
    gain = PIECE_VALUES[captured] if captured else 0
    if move.promotion:
        gain += PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN]
    return gain


_SEE_INF = 100000


def _capture_sort_key(board: chess.Board, move: chess.Move) -> tuple[int, int]:
    """最轻攻击子优先、同子高升变优先，配合 Alpha-Beta 极速触发剪枝。"""
    attacker = board.piece_type_at(move.from_square)
    attacker_val = PIECE_VALUES[attacker] if attacker else _SEE_INF
    promo_val = PIECE_VALUES[move.promotion] if move.promotion else 0
    return attacker_val, -promo_val


def _best_recapture(
    board: chess.Board,
    target: chess.Square,
    alpha: int = 0,
    beta: int = _SEE_INF,
) -> int:
    """
    同一格上的合法交换树（带数学等价的 Alpha-Beta 剪枝与最轻子优先排序）；
    双方均可随时以 0 分（stand-pat）结束局部兑换。
    """
    if alpha < 0:
        alpha = 0
    if alpha >= beta:
        return alpha

    captures = list(board.generate_legal_captures(to_mask=chess.BB_SQUARES[target]))
    if not captures:
        return alpha
    if len(captures) > 1:
        captures.sort(key=lambda mv: _capture_sort_key(board, mv))

    for capture in captures:
        gain = _capture_value(board, capture)
        if gain <= alpha:
            continue
        board.push(capture)
        reply = _best_recapture(board, target, max(0, gain - beta), gain - alpha)
        board.pop()
        value = gain - reply
        if value > alpha:
            alpha = value
            if alpha >= beta:
                return alpha
    return alpha


def see_move(board: chess.Board, move: chess.Move) -> int:
    """以走子方视角估计本步和落点的连续合法回吃，单位为厘兵。"""
    piece = board.piece_at(move.from_square) if move else None
    if piece is None or board.piece_type_at(move.to_square) == chess.KING:
        return 0

    probe = board.copy(stack=False)
    if probe.turn != piece.color:
        probe.turn = piece.color
        probe.ep_square = None
    # 少数几何探针故意忽略无关将军；首步仍必须遵守棋子的走法。
    if not probe.is_pseudo_legal(move):
        return 0
    gain = _capture_value(probe, move)
    probe.push(move)
    if probe.is_seventyfive_moves():
        return gain
    reply = _best_recapture(probe, move.to_square)
    if probe.ep_square is not None:
        # 双步推进后，对方可以在另一个落点开启合法的过路兵交换。
        for ep in probe.generate_legal_ep():
            probe.push(ep)
            value = PIECE_VALUES[chess.PAWN] - _best_recapture(probe, ep.to_square)
            probe.pop()
            reply = max(reply, value)
    return gain - reply


def best_capture_on_square(
    board: chess.Board,
    sq: chess.Square,
    attacker_color: chess.Color,
    *,
    ignore_unrelated_check: bool = False,
) -> tuple[int, Optional[chess.Move]]:
    """
    评估 attacker_color 若立即攻打目标格 sq（含合法吃过路兵），返回成对的
    (最佳单格交换净收益 cp, 对应具体吃子着法 Move)，严格尊重绝对牵制与过路兵横向牵制。
    """
    target = board.piece_at(sq)
    if target is None or target.color == attacker_color:
        return 0, None

    probe = board.copy(stack=False)
    probe.turn = attacker_color

    candidate_moves: list[chess.Move] = []

    # 1. 直接攻打 sq 的棋子
    for att_sq in probe.attackers(attacker_color, sq):
        att_piece = probe.piece_at(att_sq)
        if att_piece is None:
            continue
        promo = (
            chess.QUEEN
            if att_piece.piece_type == chess.PAWN and chess.square_rank(sq) in (0, 7)
            else None
        )
        cand_move = chess.Move(att_sq, sq, promotion=promo)
        if ignore_unrelated_check:
            if not is_piece_capture_pin_legal(probe, att_sq, sq, attacker_color):
                continue
        else:
            # 无论当前是否轮到 attacker_color，均用 probe.legal_moves 完整核验绝对牵制与应将合法性
            if cand_move not in probe.legal_moves:
                continue
        candidate_moves.append(cand_move)

    # 2. 合法吃过路兵（若目标格 sq 正是当前可被吃过路兵的受害兵格）
    if board.ep_square is not None and board.turn == attacker_color and target.piece_type == chess.PAWN:
        for mv in board.legal_moves:
            if board.is_en_passant(mv) and move_captured_square(board, mv) == sq:
                candidate_moves.append(mv)

    if not candidate_moves:
        return 0, None

    best_see = -99999
    best_move: Optional[chess.Move] = None
    for cand_move in candidate_moves:
        val = see_move(probe, cand_move)
        if val > best_see:
            best_see = val
            best_move = cand_move

    if best_move is None:
        return 0, None
    return best_see, best_move


def max_attacker_see_on_square(
    board: chess.Board,
    sq: chess.Square,
    attacker_color: chess.Color,
    *,
    ignore_unrelated_check: bool = False,
) -> tuple[int, Optional[chess.Square]]:
    """
    评估 attacker_color 若立即攻打目标格 sq，最佳单格交换净收益（cp）及最佳发起攻击格。
    """
    best_see, best_move = best_capture_on_square(
        board, sq, attacker_color, ignore_unrelated_check=ignore_unrelated_check
    )
    if best_move is None:
        return 0, None
    return best_see, best_move.from_square


def material_balance_cp(board: chess.Board, perspective: chess.Color) -> int:
    """计算相对于 perspective 的净子力分值（不含王）。"""
    score = 0
    for ptype in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        val = PIECE_VALUES[ptype]
        score += val * len(board.pieces(ptype, perspective))
        score -= val * len(board.pieces(ptype, not perspective))
    return score


def ray_squares_between(sq1: chess.Square, sq2: chess.Square) -> list[str]:
    """返回 sq1 到 sq2 之间的直线/斜线路径格名（含端点）。"""
    between = chess.SquareSet.between(sq1, sq2)
    ordered = [sq1] + sorted(
        list(between),
        key=lambda s: max(
            abs(chess.square_file(s) - chess.square_file(sq1)),
            abs(chess.square_rank(s) - chess.square_rank(sq1)),
        ),
    ) + [sq2]
    return [sq_name(s) for s in ordered]
