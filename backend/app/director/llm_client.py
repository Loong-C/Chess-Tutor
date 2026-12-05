"""
多模型 LLM Coach & Director 客户端（支持 DeepSeek 与 Google Gemini）：
- 通过 providers.py 按请求动态路由至对应 Provider 客户端与推理参数
- 自动处理 API Key 缺失、参数兼容回退与异常降级
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from app.config import get_settings
from app.director.personas import get_persona
from app.director.prompts import build_system_prompt, build_user_prompt
from app.director.providers import (
    ProviderClientPool,
    build_chat_kwargs,
    get_provider_pool,
    resolve_model_spec,
)
from app.director.validator import validate_and_sanitize_chunk
from app.schemas.commentary import ChunkSummary, LLMChunkOutput
from app.schemas.game import GameHeaders
from app.schemas.move_fact import MoveCategory, MoveFact

logger = logging.getLogger(__name__)

JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _extract_json_dict(content: str) -> Optional[dict[str, Any]]:
    text = content.strip()
    if not text:
        return None
    text = JSON_FENCE_RE.sub("", text).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


class LLMDirectorClient:
    def __init__(self, provider_pool: Optional[ProviderClientPool] = None) -> None:
        self._settings = get_settings()
        self._providers = provider_pool or get_provider_pool()

    def is_model_configured(self, model_id: Optional[str] = None) -> bool:
        spec = resolve_model_spec(model_id)
        return self._providers.is_provider_configured(spec.provider)

    @property
    def is_configured(self) -> bool:
        return self.is_model_configured(None)

    async def generate_chunk(
        self,
        *,
        chunk_id: int,
        facts: list[MoveFact],
        headers: GameHeaders,
        persona_id: str,
        prev_summary: Optional[ChunkSummary],
        symbolic_context: dict[str, object],
        model_id: Optional[str] = None,
    ) -> LLMChunkOutput:
        if not facts:
            return LLMChunkOutput(chunk_id=chunk_id, ply_range=(1, 1))

        spec = resolve_model_spec(model_id)
        client = self._providers.get_client(spec.provider)
        if client is None:
            logger.warning(
                "API key for provider '%s' (model=%s) not configured; using fallback.",
                spec.provider,
                spec.id,
            )
            return validate_and_sanitize_chunk(
                chunk_id=chunk_id, facts=facts, raw_llm_output=None
            )

        persona = get_persona(persona_id)
        messages = [
            {"role": "system", "content": build_system_prompt(persona)},
            {
                "role": "user",
                "content": build_user_prompt(
                    chunk_id=chunk_id,
                    facts=facts,
                    headers=headers,
                    prev_summary=prev_summary,
                    symbolic_context=symbolic_context,
                ),
            },
        ]

        has_complex_critical = any(
            f.category in (MoveCategory.BRILLIANT, MoveCategory.GREAT) for f in facts
        )
        effort = (
            self._settings.LLM_CRITICAL_REASONING_EFFORT
            if has_complex_critical
            else self._settings.LLM_DEFAULT_REASONING_EFFORT
        )
        kwargs = build_chat_kwargs(
            spec,
            messages,
            reasoning_effort=effort,
            thinking_enabled=self._settings.LLM_THINKING_ENABLED,
        )

        raw_dict: Optional[dict[str, Any]] = None
        for attempt in range(2):
            try:
                resp = await client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                raw_dict = _extract_json_dict(content)
                if raw_dict is not None:
                    break
                logger.warning(
                    "Chunk %d (%s) returned non-JSON content on attempt %d",
                    chunk_id,
                    spec.id,
                    attempt + 1,
                )
            except Exception as exc:
                logger.error(
                    "LLM call failed for chunk %d (%s, attempt %d): %s",
                    chunk_id,
                    spec.id,
                    attempt + 1,
                    exc,
                )
                if attempt == 0 and "reasoning_effort" in kwargs:
                    kwargs.pop("reasoning_effort", None)
                    continue
                break

        return validate_and_sanitize_chunk(
            chunk_id=chunk_id,
            facts=facts,
            raw_llm_output=raw_dict,
        )
