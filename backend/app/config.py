"""
全局配置管理：
- 优先读取环境变量 / 项目根目录 .env
- DEEPSEEK_API_KEY 未设置时，开发环境自动回退读取 ../api/deepseek-api.txt（已受 .gitignore 保护）
- STOCKFISH_PATH 未设置时，自动探测 backend/bin/stockfish/ 下的可执行文件或 PATH 中的 stockfish
"""
from __future__ import annotations

import os
import platform
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # === LLM 配置（支持 DeepSeek 与 Google Gemini 多模型切换）===
    DEEPSEEK_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.deepseek.com"
    LLM_MODEL: str = "gemini-4-hydrogen"
    GEMINI_API_KEY: str = ""
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    LLM_THINKING_ENABLED: bool = True
    LLM_DEFAULT_REASONING_EFFORT: Literal["low", "medium", "high"] = "low"
    LLM_CRITICAL_REASONING_EFFORT: Literal["low", "medium", "high"] = "medium"
    LLM_TIMEOUT_SECONDS: int = 90
    COACH_PERSONA: str = "gentle_mentor"

    # === Stockfish 引擎配置 ===
    STOCKFISH_PATH: str = ""
    ENGINE_POOL_SIZE: int = 3
    ENGINE_DEPTH: int = 16
    ENGINE_BOOK_DEPTH: int = 13
    ENGINE_MULTIPV: int = 3
    ENGINE_MOVETIME_MS: int = 280
    ENGINE_HASH_MB: int = 64

    # === 缓存与网关 ===
    ENABLE_LOCAL_CACHE: bool = True
    CACHE_DIR: str = str(BACKEND_DIR / ".cache" / "games")
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    def _read_local_key_file(self, filename: str) -> str:
        key_file = PROJECT_ROOT / "api" / filename
        if not key_file.exists():
            return ""
        raw = key_file.read_text(encoding="utf-8").strip()
        if not raw:
            return ""
        # 兼容裸 Key 或 "API_KEY=xxx" 两种本地文本格式
        if "=" in raw and not raw.startswith(("sk-", "AIza")):
            return raw.split("=", 1)[-1].strip()
        return raw

    def resolve_api_key(self) -> str:
        """解析 DeepSeek API Key：环境变量优先，缺失时回退读取本地 api/deepseek-api.txt。"""
        if self.DEEPSEEK_API_KEY and self.DEEPSEEK_API_KEY.strip():
            return self.DEEPSEEK_API_KEY.strip()
        return self._read_local_key_file("deepseek-api.txt")

    def resolve_gemini_api_key(self) -> str:
        """解析 Gemini API Key：环境变量优先，缺失时回退读取本地 api/gemini-api.txt。"""
        if self.GEMINI_API_KEY and self.GEMINI_API_KEY.strip():
            return self.GEMINI_API_KEY.strip()
        return self._read_local_key_file("gemini-api.txt")

    def resolve_stockfish_path(self) -> Path:
        """自动解析 Stockfish 可执行文件路径。"""
        if self.STOCKFISH_PATH:
            p = Path(self.STOCKFISH_PATH)
            if p.exists():
                return p
            raise FileNotFoundError(f"Configured STOCKFISH_PATH does not exist: {p}")

        bin_dir = BACKEND_DIR / "bin" / "stockfish"
        if bin_dir.exists():
            for path in bin_dir.rglob("*"):
                if path.is_file() and "stockfish" in path.name.lower():
                    if platform.system() == "Windows" and path.suffix.lower() == ".exe":
                        return path
                    if platform.system() != "Windows" and os.access(path, os.X_OK):
                        return path

        in_path = shutil.which("stockfish")
        if in_path:
            return Path(in_path)

        raise FileNotFoundError(
            "Stockfish executable not found. Run `python backend/scripts/setup_assets.py` "
            "or set STOCKFISH_PATH in .env."
        )

    @property
    def eco_index_path(self) -> Path:
        return BACKEND_DIR / "data" / "eco_index.json"

    @property
    def sample_games_dir(self) -> Path:
        return BACKEND_DIR / "data" / "sample_games"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
