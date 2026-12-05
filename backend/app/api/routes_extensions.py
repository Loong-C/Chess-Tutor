"""
远期扩展预留接口存根（Extension Hooks）：
MVP 阶段暂不开放实现，但清晰定义未来以下三大模块的接口契约：
1. 局面自由追问（POST /api/positions/what-if -> 复用 analyze_transition()）
2. 棋手能力雷达图与水平评级（GET /api/players/{player_id}/radar -> 聚合 MoveFact.skill_tags）
3. 人机教练对弈（POST /api/play/engine-move -> 复用 StockfishPool + UCI_LimitStrength）
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/extensions", tags=["future-extensions"])


class WhatIfRequest(BaseModel):
    fen: str
    candidate_move_san: str
    question: str = "如果这里走这步会怎样？"
    persona: str = "gentle_mentor"


@router.post("/positions/what-if")
async def what_if_position_stub(req: WhatIfRequest) -> dict:
    """[远期规划] 局面自由追问接口占位：将直接复用 StockfishPool + analyze_transition()。"""
    raise HTTPException(
        status_code=501,
        detail="局面自由追问（What-If）已预留底层 analyze_transition 架构接口，将在下一版本开放。",
    )


@router.get("/players/{player_id}/radar")
async def player_radar_stub(player_id: str) -> dict:
    """[远期规划] 六维能力雷达图与棋手水平评级接口占位。"""
    raise HTTPException(
        status_code=501,
        detail="棋手能力雷达图与水平评级已预留 MoveFact.skill_tags 数据采集字段，将在持久化版本开放。",
    )
