"""Lichess Logistic 期望胜率模型、引擎地平线一致性修正与着法六分类器。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional

import chess

from app.schemas.move_fact import CommentaryTier, GamePhase, MoveCategory, OpeningInfo

# Lichess 实证校准的 Logistic 斜率常数
LICHESS_WIN_MULTIPLIER = 0.00368208
CP_CLAMP = 1000


@dataclass
class EngineLine:
    multipv: int
    cp_white: Optional[int]
    mate_white: Optional[int]
    win_pct_white: float
    pv_uci: list[str] = field(default_factory=list)


@dataclass
class PositionEval:
    fen: str
    lines: list[EngineLine]
    is_terminal: bool = False
    terminal_winner: Optional[Literal["white", "black", "draw"]] = None
    termination: Optional[str] = None
    legal_moves_count: Optional[int] = None
    repetition_count: Optional[int] = None
    claimable_draw: Optional[str] = None

    @classmethod
    def from_outcome(
        cls, board: chess.Board, outcome: chess.Outcome, repetition_count: Optional[int] = None
    ) -> PositionEval:
        winner: Literal["white", "black", "draw"] = (
            "draw" if outcome.winner is None else "white" if outcome.winner else "black"
        )
        mate = outcome.termination == chess.Termination.CHECKMATE
        score = EngineLine(1, None if mate else 0, 0 if mate else None,
                           cp_to_win_pct_white(None, None, winner), [])
        return cls(
            board.fen(), [score], is_terminal=True, terminal_winner=winner,
            termination=outcome.termination.name.lower(), legal_moves_count=board.legal_moves.count(),
            repetition_count=repetition_count,
        )

    @property
    def best_line(self) -> EngineLine:
        return self.lines[0]

    @property
    def best_move_uci(self) -> str:
        if self.lines and self.lines[0].pv_uci:
            return self.lines[0].pv_uci[0]
        return ""

    @property
    def win_pct_white(self) -> float:
        return self.lines[0].win_pct_white if self.lines else 50.0

    @property
    def cp_white(self) -> Optional[int]:
        return self.lines[0].cp_white if self.lines else 0

    @property
    def mate_white(self) -> Optional[int]:
        return self.lines[0].mate_white if self.lines else None


def cp_to_win_pct_white(
    cp_white: Optional[int],
    mate_white: Optional[int],
    terminal_winner: Optional[Literal["white", "black", "draw"]] = None,
) -> float:
    """将白方视角的厘兵/杀棋步数转换为白方期望胜率 [0.0, 100.0]。"""
    if terminal_winner == "white":
        return 100.0
    if terminal_winner == "black":
        return 0.0
    if terminal_winner == "draw":
        return 50.0

    if mate_white is not None:
        if mate_white > 0:
            return round(max(99.0, 100.0 - 0.1 * (mate_white - 1)), 2)
        if mate_white < 0:
            return round(min(1.0, 0.1 * (abs(mate_white) - 1)), 2)
        return 50.0

    cp = max(-CP_CLAMP, min(CP_CLAMP, cp_white or 0))
    win = 100.0 / (1.0 + math.exp(-LICHESS_WIN_MULTIPLIER * cp))
    return round(win, 2)


def white_to_mover_win(win_pct_white: float, mover: Literal["white", "black"]) -> float:
    return win_pct_white if mover == "white" else round(100.0 - win_pct_white, 2)


def detect_game_phase(board: chess.Board, ply: int, in_book: bool = False) -> GamePhase:
    """基于非兵子力权重与回合数判定开局/中局/残局阶段。"""
    if in_book:
        return GamePhase.OPENING

    weights = {
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
    }
    npm = 0
    for ptype, w in weights.items():
        npm += w * (
            len(board.pieces(ptype, chess.WHITE)) + len(board.pieces(ptype, chess.BLACK))
        )

    if npm <= 24:
        return GamePhase.ENDGAME
    if ply <= 18 and npm >= 46:
        return GamePhase.OPENING
    return GamePhase.MIDDLEGAME


def compute_uniqueness_gap(
    eval_before: PositionEval, mover: Literal["white", "black"]
) -> float:
    """计算走子前 PV1 与 PV2 的走子方期望胜率落差，用于识别唯一解与妙手。"""
    if len(eval_before.lines) < 2:
        return 0.0
    w1 = white_to_mover_win(eval_before.lines[0].win_pct_white, mover)
    w2 = white_to_mover_win(eval_before.lines[1].win_pct_white, mover)
    return round(max(0.0, w1 - w2), 2)


def detect_mate_distance_change(
    mover: Literal["white", "black"],
    eval_before: PositionEval,
    eval_after: PositionEval,
) -> Optional[str]:
    """区分必杀局中的杀距变化（更慢/更快/丢杀/入杀），避免 M4->M6 被静默当作同等首选。"""
    mover_sign = 1 if mover == "white" else -1
    mb = eval_before.mate_white
    ma = eval_after.mate_white
    before_win_mate = mb is not None and (mb * mover_sign > 0)
    after_win_mate = ma is not None and (ma * mover_sign > 0)
    before_lose_mate = mb is not None and (mb * mover_sign < 0)
    after_lose_mate = ma is not None and (ma * mover_sign < 0)

    if eval_after.termination == "checkmate" and eval_after.terminal_winner == mover:
        return "delivered_mate"
    if eval_before.legal_moves_count == 1:
        return None
    if before_win_mate and after_win_mate and mb is not None and ma is not None:
        # 走前为 M_k，最优走一步后应变为 M_(k-1)；若仍 >= k 则说明拖慢了杀棋步数
        if abs(ma) >= abs(mb):
            return "slower_mate"
        return "on_pace_mate"
    if before_win_mate and not after_win_mate:
        return "lost_mate"
    if not before_lose_mate and after_lose_mate:
        return "walked_into_mate"
    if before_lose_mate and after_lose_mate and mb is not None and ma is not None:
        if abs(ma) > abs(mb):
            return "prolonged_defense"
        if abs(ma) < abs(mb):
            return "faster_loss"
    return None


def classify_move(
    *,
    ply: int,
    mover: Literal["white", "black"],
    played_uci: str,
    eval_before: PositionEval,
    eval_after: PositionEval,
    opening: Optional[OpeningInfo],
    is_sacrifice: bool = False,
    has_sharp_punishment_tactic: bool = False,
) -> tuple[MoveCategory, CommentaryTier, float, float]:
    """
    综合 Lichess 胜率差、地平线一致性修正、PV1-PV2 稀缺度与弃子特征进行着法分类。
    返回: (category, tier, mover_win_delta, uniqueness_gap)
    """
    best_uci = eval_before.best_move_uci
    is_top_choice = bool(best_uci and played_uci == best_uci)
    if eval_before.legal_moves_count == 1:
        category = MoveCategory.BOOK if opening is not None and ply <= 24 else MoveCategory.BEST
        return category, CommentaryTier.CONCISE, 0.0, 0.0

    win_before_mover = white_to_mover_win(eval_before.win_pct_white, mover)
    win_after_mover = white_to_mover_win(eval_after.win_pct_white, mover)
    raw_uniqueness_gap = compute_uniqueness_gap(eval_before, mover)
    # 稀缺度严格归属走前首选着法：非首选着绝不借用 PV1 的稀缺度去领 GREAT/BRILLIANT
    uniqueness_gap = raw_uniqueness_gap if is_top_choice else 0.0

    # 检查是否错失简单强行杀棋或直接送入对手强行杀棋
    mate_before = eval_before.mate_white
    mate_after = eval_after.mate_white
    mover_sign = 1 if mover == "white" else -1
    walked_into_mate = (
        mate_after is not None
        and (mate_after * mover_sign < 0)
        and not (mate_before is not None and (mate_before * mover_sign < 0))
    )
    missed_forced_mate = (
        mate_before is not None
        and (mate_before * mover_sign > 0)
        and abs(mate_before) <= 4
        and not (mate_after is not None and (mate_after * mover_sign > 0))
        and not (eval_after.termination == "checkmate" and eval_after.terminal_winner == mover)
        and win_after_mover < 75.0
    )

    # 引擎地平线一致性修正：
    # - 常规情况下，若走出引擎首选 PV1[0]，不因多看深 1 层微小波动而判为亏损；
    # - 但若出现严重地平线冲突（走前浅搜误把送杀步当 PV1，走后发现直接被强制杀棋），
    #   绝不把 mover_win_delta 强行归零，保留真实胜率跌落！
    resolved_draw = eval_after.is_terminal and eval_after.terminal_winner == "draw"
    if is_top_choice and not (walked_into_mate or missed_forced_mate or resolved_draw):
        mover_win_delta = 0.0
    else:
        mover_win_delta = round(win_after_mover - win_before_mover, 2)
        if mover_win_delta > 0.0:
            mover_win_delta = 0.0

    win_loss = max(0.0, -mover_win_delta)

    # 1. 开局理论步（且未出现离谱亏损或送杀）
    if opening is not None and ply <= 24 and win_loss < 5.0 and not walked_into_mate:
        return MoveCategory.BOOK, CommentaryTier.CONCISE, mover_win_delta, uniqueness_gap

    # 2. 漏着 / 失误 / 不精准
    if win_loss >= 20.0 or walked_into_mate or missed_forced_mate:
        return MoveCategory.BLUNDER, CommentaryTier.CRITICAL, mover_win_delta, uniqueness_gap

    if win_loss >= 10.0:
        return MoveCategory.MISTAKE, CommentaryTier.CRITICAL, mover_win_delta, uniqueness_gap

    if win_loss >= 5.0:
        tier = (
            CommentaryTier.CRITICAL
            if (win_loss >= 7.5 and has_sharp_punishment_tactic)
            else CommentaryTier.CONCISE
        )
        return MoveCategory.INACCURACY, tier, mover_win_delta, uniqueness_gap

    # 3. 妙手 (!!) 与唯一解 (!)：严格要求为引擎首选或实证未劣于 PV1 且稀缺度归属本着
    if is_top_choice and win_loss <= 2.0 and win_after_mover >= 45.0:
        if is_sacrifice and uniqueness_gap >= 8.0 and (
            win_before_mover <= 94.0 or (eval_after.mate_white is not None and abs(eval_after.mate_white) <= 3)
        ):
            return MoveCategory.BRILLIANT, CommentaryTier.CRITICAL, mover_win_delta, uniqueness_gap
        if uniqueness_gap >= 12.0 and 18.0 <= win_before_mover <= 88.0:
            return MoveCategory.GREAT, CommentaryTier.CRITICAL, mover_win_delta, uniqueness_gap

    # 4. 杀距明显拖慢（如 M4 -> M6）时仍属可行好棋（GOOD），不标为最佳（BEST）
    mate_change = detect_mate_distance_change(mover, eval_before, eval_after)
    if mate_change == "slower_mate" and not is_top_choice:
        return MoveCategory.GOOD, CommentaryTier.CONCISE, mover_win_delta, uniqueness_gap

    # 5. 常规稳健步（区分首选 BEST 与稳健 GOOD）
    if is_top_choice or win_loss <= 0.8:
        return MoveCategory.BEST, CommentaryTier.CONCISE, mover_win_delta, uniqueness_gap

    return MoveCategory.GOOD, CommentaryTier.CONCISE, mover_win_delta, uniqueness_gap
