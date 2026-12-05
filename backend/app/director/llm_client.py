"""
LLM Coach & Director 客户端（对接 deepseek-flash）：
- 默认全程开启思考模式（已确认决策）：常规段 reasoning_effort="low"，含妙手/唯一解段自动升至 "medium"
- 使用 OpenAI Async SDK + response_format={"type": "json_object"}
- 自动处理 API Key 缺失、网络超时或 JSON 异常，交由 Validator 优雅降级
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from openai import AsyncOpenAI

from app.config import get_settings
from app.director.personas import get_persona
from app.director.prompts import build_system_prompt, build_user_prompt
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
        # 尝试截取最外层 { ... }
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
    def __init__(self) -> None:
        settings = get_settings()
        self._settings = settings
        api_key = settings.resolve_api_key()
        self._client: Optional[AsyncOpenAI] = (
            AsyncOpenAI(
                api_key=api_key,
                base_url=settings.LLM_BASE_URL,
                timeout=float(settings.LLM_TIMEOUT_SECONDS),
            )
            if api_key
            else None
        )

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    async def generate_chunk(
        self,
        *,
        chunk_id: int,
        facts: list[MoveFact],
        headers: GameHeaders,
        persona_id: str,
        prev_summary: Optional[ChunkSummary],
        symbolic_context: dict[str, object],
    ) -> LLMChunkOutput:
        if not facts:
            return LLMChunkOutput(chunk_id=chunk_id, ply_range=(1, 1))

        if self._client is None:
            logger.warning("DeepSeek API key not configured; using deterministic fallback.")
            return validate_and_sanitize_chunk(
                chunk_id=chunk_id, facts=facts, raw_llm_output=None
            )

        persona = get_persona(persona_id)
        system_prompt = build_system_prompt(persona)
        user_prompt = build_user_prompt(
            chunk_id=chunk_id,
            facts=facts,
            headers=headers,
            prev_summary=prev_summary,
            symbolic_context=symbolic_context,
        )

        has_complex_critical = any(
            f.category in (MoveCategory.BRILLIANT, MoveCategory.GREAT) for f in facts
        )
        enable_thinking = self._settings.LLM_THINKING_ENABLED

        kwargs: dict[str, Any] = {
            "model": self._settings.LLM_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "extra_body": {
                "thinking": {"type": "enabled" if enable_thinking else "disabled"}
            },
        }
        if enable_thinking:
            kwargs["reasoning_effort"] = (
                self._settings.LLM_CRITICAL_REASONING_EFFORT
                if has_complex_critical
                else self._settings.LLM_DEFAULT_REASONING_EFFORT
            )
        else:
            kwargs["temperature"] = 0.3

        raw_dict: Optional[dict[str, Any]] = None
        for attempt in range(2):
            try:
                resp = await self._client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                raw_dict = _extract_json_dict(content)
                if raw_dict is not None:
                    break
                logger.warning(
                    "Chunk %d returned non-JSON content on attempt %d", chunk_id, attempt + 1
                )
            except Exception as exc:
                logger.error(
                    "LLM call failed for chunk %d (attempt %d): %s", chunk_id, attempt + 1, exc
                )
                # 如果是因为服务端不支持某个参数（例如某些代理不支持 reasoning_effort），第 2 次去掉 reasoning_effort 重试
                if attempt == 0 and "reasoning_effort" in kwargs:
                    kwargs.pop("reasoning_effort", None)
                    continue
                break

        return validate_and_sanitize_chunk(
            chunk_id=chunk_id,
            facts=facts,
            raw_llm_output=raw_dict,
        )
