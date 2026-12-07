"""
GameRepository 抽象协议与 MVP 本地缓存实现：
- 按规范化对局内容 (start_fen + uci_moves) 的 SHA-256 哈希 + persona ID 持久化至 backend/.cache/games/
- 同一棋谱重复打开实现 0 秒瞬开且免重复消耗 DeepSeek Token
- 远期接入用户系统与 PostgreSQL 时只需替换此 Repository 实现，无需改动 Engine / Symbolic / Director 层
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional, Protocol

from pydantic import BaseModel

from app.config import get_settings
from app.schemas.commentary import MoveCommentary
from app.schemas.game import GameHeaders, PlySnapshot
from app.schemas.move_fact import MoveFact

logger = logging.getLogger(__name__)

# 升级解说提示词或语义提取算法时递增版本号，自动淘汰旧版缓存
CACHE_SCHEMA_VERSION = "v8"


class CachedGameRecord(BaseModel):
    pgn_hash: str
    persona: str
    model: str = "gemini-4-hydrogen"
    headers: GameHeaders
    plies: list[PlySnapshot]
    facts: dict[int, MoveFact]
    commentaries: dict[int, MoveCommentary]


class GameRepository(Protocol):
    def get_cached(
        self, pgn_hash: str, persona: str, model: str = "gemini-4-hydrogen"
    ) -> Optional[CachedGameRecord]: ...
    def save_cached(self, record: CachedGameRecord) -> None: ...


def compute_game_hash(start_fen: str, moves_uci: list[str]) -> str:
    canonical = f"{start_fen}|{' '.join(moves_uci)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class LocalJsonGameRepository:
    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        settings = get_settings()
        self._enabled = settings.ENABLE_LOCAL_CACHE
        self._dir = cache_dir or Path(settings.CACHE_DIR)
        if self._enabled:
            self._dir.mkdir(parents=True, exist_ok=True)

    def _file_path(self, pgn_hash: str, persona: str, model: str = "gemini-4-hydrogen") -> Path:
        safe_persona = "".join(c for c in persona if c.isalnum() or c in ("_", "-")) or "default"
        safe_model = "".join(c for c in model if c.isalnum() or c in ("_", "-", ".")) or "default"
        return self._dir / f"{pgn_hash}_{safe_model}_{safe_persona}_{CACHE_SCHEMA_VERSION}.json"

    def get_cached(
        self, pgn_hash: str, persona: str, model: str = "gemini-4-hydrogen"
    ) -> Optional[CachedGameRecord]:
        if not self._enabled:
            return None
        path = self._file_path(pgn_hash, persona, model)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return CachedGameRecord.model_validate(raw)
        except Exception as exc:
            logger.warning("Failed to load cached game %s: %s", path.name, exc)
            return None

    def save_cached(self, record: CachedGameRecord) -> None:
        if not self._enabled:
            return
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            path = self._file_path(record.pgn_hash, record.persona, record.model)
            path.write_text(
                record.model_dump_json(indent=None),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save game cache %s: %s", record.pgn_hash, exc)


_global_repo: Optional[LocalJsonGameRepository] = None


def get_game_repo() -> LocalJsonGameRepository:
    global _global_repo
    if _global_repo is None:
        _global_repo = LocalJsonGameRepository()
    return _global_repo
