"""核心对局复盘 API：导入、示例名局库、教练人格列表、SSE 流式进度与跨段插队调度。"""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from app.config import get_settings
from app.director.personas import list_personas
from app.director.providers import get_provider_pool, list_available_models, resolve_model_spec
from app.director.qa_service import get_qa_service
from app.orchestrator.review_pipeline import get_orchestrator
from app.schemas.game import (
    GameDetailResponse,
    GameImportRequest,
    GameImportResponse,
    PrioritizeRequest,
    SampleGameSummary,
)
from app.schemas.qa import PositionAskRequest, PositionAskResponse

router = APIRouter(prefix="/api", tags=["review"])


@router.get("/health")
async def health_check() -> dict[str, Any]:
    settings = get_settings()
    default_spec = resolve_model_spec(None)
    return {
        "status": "ok",
        "model": settings.LLM_MODEL,
        "thinking_enabled": settings.LLM_THINKING_ENABLED,
        "api_key_configured": get_provider_pool().is_provider_configured(default_spec.provider),
        "deepseek_configured": bool(settings.resolve_api_key()),
        "gemini_configured": bool(settings.resolve_gemini_api_key()),
        "cache_enabled": settings.ENABLE_LOCAL_CACHE,
    }


@router.get("/models")
async def get_models() -> list[dict[str, Any]]:
    """返回可用的 AI 模型列表（含 DeepSeek 与 Google Gemini 可用状态）。"""
    return list_available_models()


@router.get("/samples", response_model=list[SampleGameSummary])
async def get_sample_games() -> list[SampleGameSummary]:
    catalog_path = get_settings().sample_games_dir / "catalog.json"
    if not catalog_path.exists():
        return []
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    return [SampleGameSummary.model_validate(item) for item in raw]


@router.get("/personas")
async def get_coach_personas() -> list[dict[str, str]]:
    """返回已注册的教练人格列表（为后续人格调教与切换功能预留接口）。"""
    return list_personas()


@router.post("/games", response_model=GameImportResponse)
async def import_game(req: GameImportRequest) -> GameImportResponse:
    orchestrator = get_orchestrator()
    try:
        session = await orchestrator.import_game(
            req.pgn,
            force_reanalyze=req.force_reanalyze,
            persona=req.persona,
            model=req.model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return session.to_import_response()


@router.get("/games/{game_id}", response_model=GameDetailResponse)
async def get_game_detail(game_id: str) -> GameDetailResponse:
    session = get_orchestrator().get_session(game_id)
    if session is None:
        raise HTTPException(status_code=404, detail="对局不存在或已过期")
    return session.to_detail_response()


@router.get("/games/{game_id}/stream")
async def stream_game_review(game_id: str) -> EventSourceResponse:
    orchestrator = get_orchestrator()
    if orchestrator.get_session(game_id) is None:
        raise HTTPException(status_code=404, detail="对局不存在或已过期")

    async def event_generator():
        async for evt in orchestrator.subscribe_sse(game_id):
            yield {
                "event": evt["event"],
                "data": json.dumps(evt["data"], ensure_ascii=False),
            }

    return EventSourceResponse(event_generator())


@router.post("/games/{game_id}/prioritize")
async def prioritize_game_ply(game_id: str, req: PrioritizeRequest) -> dict[str, Any]:
    """当玩家点击尚未生成的远端回合时，将该回合所属分段提至 LLM 队列首位。"""
    orchestrator = get_orchestrator()
    if orchestrator.get_session(game_id) is None:
        raise HTTPException(status_code=404, detail="对局不存在或已过期")
    accepted = orchestrator.prioritize_ply(game_id, req.ply)
    return {"accepted": accepted, "ply": req.ply}


@router.post("/positions/ask", response_model=PositionAskResponse)
async def ask_position_coach(req: PositionAskRequest) -> PositionAskResponse:
    """
    交互式「问教练 / 自由试下追问」接口：
    支持基于棋盘拖出的试下走法或问题文本中的招法，由 Stockfish 实算并由教练通俗解答。
    """
    qa_service = get_qa_service()
    try:
        return await qa_service.ask(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
