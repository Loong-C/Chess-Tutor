"""基础盘面差分器与 X-Ray 感知静态交换评估（Static Exchange Evaluation, SEE）。"""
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


def _least_valuable_attacker(
    board: chess.Board, sq: chess.Square, color: chess.Color
) -> Optional[chess.Square]:
    attackers = board.attackers(color, sq)
    if not attackers:
        return None
    for ptype in (
        chess.PAWN,
        chess.KNIGHT,
        chess.BISHOP,
        chess.ROOK,
        chess.QUEEN,
        chess.KING,
    ):
        subset = attackers & board.pieces(ptype, color)
        if subset:
            return next(iter(subset))
    return None


def see_move(board: chess.Board, move: chess.Move) -> int:
    """
    X-Ray 感知的静态交换评估（SEE）。
    同时支持吃子着法与非吃子着法（判断落子到某格后是否会被对手白吃或赔子）。
    返回值单位为厘兵（cp），正值表示走子方净赚，负值表示净亏。
    """
    mover_piece = board.piece_at(move.from_square)
    if mover_piece is None:
        return 0

    b = board.copy(stack=False)
    sq = move.to_square
    mover_color = mover_piece.color

    is_ep = b.is_en_passant(move)
    if is_ep:
        captured_val = PIECE_VALUES[chess.PAWN]
        ep_captured_sq = chess.square(
            chess.square_file(sq), chess.square_rank(move.from_square)
        )
        b.remove_piece_at(ep_captured_sq)
    else:
        target_piece = b.piece_at(sq)
        captured_val = PIECE_VALUES[target_piece.piece_type] if target_piece else 0

    placed_type = move.promotion if move.promotion else mover_piece.piece_type
    if move.promotion:
        captured_val += PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN]

    gain: list[int] = [captured_val]
    b.remove_piece_at(move.from_square)
    b.set_piece_at(sq, chess.Piece(placed_type, mover_color))

    current_occupant_val = PIECE_VALUES[placed_type]
    side = not mover_color

    for _ in range(32):
        att_sq = _least_valuable_attacker(b, sq, side)
        if att_sq is None:
            break
        att_piece = b.piece_at(att_sq)
        if att_piece is None:
            break

        # 若用王吃子但移走王后对手仍有攻击子看守该格，王不能送吃
        if att_piece.piece_type == chess.KING:
            b.remove_piece_at(att_sq)
            still_defended = bool(b.attackers(not side, sq))
            b.set_piece_at(att_sq, att_piece)
            if still_defended:
                break

        gain.append(current_occupant_val - gain[-1])
        current_occupant_val = PIECE_VALUES[att_piece.piece_type]
        b.remove_piece_at(att_sq)
        b.set_piece_at(sq, att_piece)
        side = not side

    for d in range(len(gain) - 1, 0, -1):
        gain[d - 1] = -max(-gain[d - 1], gain[d])

    return gain[0]


def max_attacker_see_on_square(
    board: chess.Board, sq: chess.Square, attacker_color: chess.Color
) -> tuple[int, Optional[chess.Square]]:
    """
    评估 attacker_color 若立即攻打目标格 sq，最佳单格交换净收益（cp）及最佳发起攻击格。
    """
    target = board.piece_at(sq)
    if target is None or target.color == attacker_color:
        return 0, None

    attackers = board.attackers(attacker_color, sq)
    if not attackers:
        return 0, None

    probe = board.copy(stack=False)
    probe.turn = attacker_color

    best_see = -99999
    best_att_sq: Optional[chess.Square] = None

    for att_sq in attackers:
        att_piece = probe.piece_at(att_sq)
        if att_piece is None:
            continue
        promo = (
            chess.QUEEN
            if att_piece.piece_type == chess.PAWN and chess.square_rank(sq) in (0, 7)
            else None
        )
        cand_move = chess.Move(att_sq, sq, promotion=promo)
        # 尊重绝对牵制（若当前行棋方即为攻击方，检查绝对合法性；否则检查非自陷将军）
        if board.turn == attacker_color and cand_move not in board.legal_moves:
            continue
        val = see_move(probe, cand_move)
        if val > best_see:
            best_see = val
            best_att_sq = att_sq

    if best_att_sq is None:
        return 0, None
    return best_see, best_att_sq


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
