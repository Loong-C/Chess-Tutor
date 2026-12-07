"""对局导入、流式进度、详情查询与远期扩展请求响应 Schema。"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.commentary import MoveCommentary
from app.schemas.move_fact import MoveFact, OpeningInfo


class GameHeaders(BaseModel):
    white: str = "White"
    black: str = "Black"
    result: str = "*"
    event: str = ""
    date: str = ""
    white_elo: Optional[str] = None
    black_elo: Optional[str] = None
    eco: Optional[str] = None
    opening_name_zh: Optional[str] = None
    opening_name_en: Optional[str] = None


class PlySnapshot(BaseModel):
    ply: int = Field(..., ge=0)
    move_number: int = Field(..., ge=0)
    mover: Optional[Literal["white", "black"]] = None
    san: Optional[str] = None
    uci: Optional[str] = None
    from_sq: Optional[str] = None
    to_sq: Optional[str] = None
    fen: str
    opening: Optional[OpeningInfo] = None


class GameImportRequest(BaseModel):
    pgn: str = Field(..., min_length=2)
    force_reanalyze: bool = False
    persona: str = "gentle_mentor"
    model: str = "gemini-4-hydrogen"


class GameImportResponse(BaseModel):
    game_id: str
    pgn_hash: str
    model: str = "gemini-4-hydrogen"
    cached: bool
    status: Literal["queued", "analyzing", "completed", "error"]
    total_plies: int
    headers: GameHeaders
    plies: list[PlySnapshot]
    facts: dict[int, MoveFact] = Field(default_factory=dict)
    commentaries: dict[int, MoveCommentary] = Field(default_factory=dict)


class GameDetailResponse(GameImportResponse):
    analyzed_plies: int = 0
    commented_plies: int = 0
    error_message: Optional[str] = None


class PrioritizeRequest(BaseModel):
    ply: int = Field(..., ge=1)


class SampleGameSummary(BaseModel):
    id: str
    title: str
    subtitle: str
    tags: list[str]
    pgn: str
