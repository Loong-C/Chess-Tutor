"""交互式「问教练 / 自由试下追问」请求与响应 Schema。"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.commentary import BoardArrow, SquareHighlight


class ChatHistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class PositionHistory(BaseModel):
    start_fen: str
    moves_san: list[str] = Field(max_length=300)


class PositionAskRequest(BaseModel):
    base_fen: str = Field(..., description="当前基准盘面 FEN（若处于沙盒模式，则为进入沙盒前的起点 FEN）")
    position_history: Optional[PositionHistory] = None
    before_move_fen: Optional[str] = Field(
        None,
        description="可选：当前主线步走之前的盘面 FEN，用于回溯“改走 X”或反事实“如果没有走上一步、对手走 Y 会怎样”",
    )
    last_move_san: Optional[str] = Field(
        None,
        description="可选：当前步刚刚走出的实战着法 SAN（如 'c3'），用于识别反事实假设中被移除的着法",
    )
    last_commentary_headline: Optional[str] = Field(
        None,
        description="可选：当前步主讲解文案，便于教练理解玩家是在追问或质疑主讲解的哪句话",
    )
    sandbox_moves_san: list[str] = Field(
        default_factory=list, max_length=6,
        description="玩家在棋盘沙盒中刚刚试下的 0~6 步着法（SAN 数组）",
    )
    question: str = Field(..., min_length=1, max_length=500)
    persona: str = "gentle_mentor"
    model: Optional[str] = None
    game_context: Optional[str] = Field(
        None, description="当前对局的轻量背景信息（如开局名、当前回合与实战刚走的招法）"
    )
    history: list[ChatHistoryTurn] = Field(default_factory=list)


VerdictType = Literal["good", "playable", "inaccuracy", "mistake", "blunder"]


class SandboxStep(BaseModel):
    san: str
    mover: Literal["white", "black"]
    verdict: VerdictType
    win_delta: float
    best_move_san: Optional[str] = None


class PositionAskResponse(BaseModel):
    answer: str
    analyzed_move_san: Optional[str] = None
    verdict: Optional[VerdictType] = None
    win_delta: Optional[float] = None
    best_move_san: Optional[str] = None
    anchor_fen: str
    arrows: list[BoardArrow] = Field(default_factory=list)
    highlights: list[SquareHighlight] = Field(default_factory=list)
    variation_label: Optional[str] = None
    variation_anchor_fen: Optional[str] = None
    variation_moves: list[str] = Field(default_factory=list)
    evaluated_sequence_san: list[str] = Field(default_factory=list)
    verdict_mover: Optional[Literal["white", "black"]] = None
    step_results: list[SandboxStep] = Field(default_factory=list)
    sandbox_error_index: Optional[int] = None
    sandbox_error_token: Optional[str] = None
    degraded_fallback: bool = False
