"""Chess-Tutor FastAPI 应用入口。"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_extensions import router as extensions_router
from app.api.routes_games import router as games_router
from app.config import get_settings
from app.director.providers import get_provider_pool, resolve_model_spec
from app.engine.eco_book import get_eco_book
from app.engine.stockfish_pool import get_stockfish_pool

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    eco = get_eco_book()
    logger.info("Loaded ECO opening book with %d positions", eco.size)

    pool = get_stockfish_pool()
    await pool.start()
    default_spec = resolve_model_spec(None)
    logger.info(
        "Chess-Tutor backend ready | model=%s | provider=%s | thinking=%s | key_loaded=%s",
        default_spec.id,
        default_spec.provider,
        settings.LLM_THINKING_ENABLED,
        get_provider_pool().is_provider_configured(default_spec.provider),
    )
    yield
    await pool.close()
    logger.info("StockfishPool closed cleanly.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Chess-Tutor AI 复盘教练后端",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list + ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(games_router)
    app.include_router(extensions_router)
    return app


app = create_app()
