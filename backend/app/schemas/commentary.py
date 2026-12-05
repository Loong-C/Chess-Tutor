"""叙事与导演层 Schema（MoveCommentary / StoryboardBeat / LLMChunkOutput）。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.move_fact import ArrowBrush

HighlightRole = Literal["threatSq", "bestSq", "keySq", "warnSq"]


class BoardArrow(BaseModel):
    orig: str = Field(..., pattern="^[a-h][1-8]$")
    dest: str = Field(..., pattern="^[a-h][1-8]$")
    brush: ArrowBrush


class SquareHighlight(BaseModel):
    square: str = Field(..., pattern="^[a-h][1-8]$")
    role: HighlightRole


class StoryboardBeat(BaseModel):
    beat_index: int = Field(..., ge=0)
    purpose: Literal["diagnosis", "punishment", "remedy", "brilliance_payoff"]
    title: str
    text: str
    anchor: Literal["after_move", "before_move"] = "after_move"
    variation_moves: list[str] = Field(default_factory=list)
    apply_shapes_at: Literal["anchor", "variation_end"] = "anchor"
    arrows: list[BoardArrow] = Field(default_factory=list)
    highlights: list[SquareHighlight] = Field(default_factory=list)


class MoveCommentary(BaseModel):
    ply: int = Field(..., ge=1)
    tier: Literal["concise", "critical"]
    headline: str
    arrows: list[BoardArrow] = Field(default_factory=list)
    highlights: list[SquareHighlight] = Field(default_factory=list)
    beats: list[StoryboardBeat] = Field(default_factory=list)
    degraded_fallback: bool = False


class ChunkSummary(BaseModel):
    narrative_arc: str = ""
    white_active_plan: str = ""
    black_active_plan: str = ""
    unresolved_tension: str = ""


class LLMChunkOutput(BaseModel):
    chunk_id: int = 0
    ply_range: tuple[int, int] = (1, 1)
    chunk_summary: ChunkSummary = Field(default_factory=ChunkSummary)
    commentaries: list[MoveCommentary] = Field(default_factory=list)
