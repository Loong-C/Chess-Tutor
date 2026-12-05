"""
多模型 Provider 注册表与客户端工厂（支持 DeepSeek + Google Gemini OpenAI 兼容端点）：
- 统一管理可用模型元信息、API Key 解析与客户端缓存
- 自动隔离各家厂商专属推理参数（DeepSeek 的 extra_body.thinking vs Gemini 的 reasoning_effort）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from openai import AsyncOpenAI

from app.config import get_settings

ProviderId = Literal["deepseek", "gemini"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: ProviderId
    api_model: str
    label_zh: str
    description: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "deepseek-flash": ModelSpec(
        id="deepseek-flash",
        provider="deepseek",
        api_model="deepseek-flash",
        label_zh="DeepSeek Flash",
        description="默认高速主力模型，性价比高、开启思考模式",
    ),
    "gemini-flash-latest": ModelSpec(
        id="gemini-flash-latest",
        provider="gemini",
        api_model="gemini-flash-latest",
        label_zh="Gemini Flash (Latest)",
        description="Google 最新高速 Flash 模型，中文流畅度与指令遵循俱佳",
    ),
    "gemini-pro-latest": ModelSpec(
        id="gemini-pro-latest",
        provider="gemini",
        api_model="gemini-pro-latest",
        label_zh="Gemini Pro (Latest)",
        description="Google 旗舰深度推理模型，复杂战术整合与反事实问答最稳健",
    ),
    "gemini-2.5-flash": ModelSpec(
        id="gemini-2.5-flash",
        provider="gemini",
        api_model="gemini-2.5-flash",
        label_zh="Gemini 2.5 Flash",
        description="经典稳定高速版，适合作为基准对照模型",
    ),
    "gemini-2.5-pro": ModelSpec(
        id="gemini-2.5-pro",
        provider="gemini",
        api_model="gemini-2.5-pro",
        label_zh="Gemini 2.5 Pro",
        description="经典深度推理版，适合关键转折步高精度对比实验",
    ),
}


def resolve_model_spec(model_id: Optional[str]) -> ModelSpec:
    settings = get_settings()
    chosen = (model_id or settings.LLM_MODEL or "deepseek-flash").strip()
    if chosen in MODEL_REGISTRY:
        return MODEL_REGISTRY[chosen]
    # 动态兼容任意未显式列入预设的 gemini-* 或 deepseek-* 模型 ID
    if chosen.lower().startswith("gemini"):
        return ModelSpec(
            id=chosen,
            provider="gemini",
            api_model=chosen,
            label_zh=chosen,
            description="自定义 Google Gemini 模型",
        )
    return ModelSpec(
        id=chosen,
        provider="deepseek",
        api_model=chosen,
        label_zh=chosen,
        description="自定义 DeepSeek / OpenAI 兼容模型",
    )


class ProviderClientPool:
    def __init__(self) -> None:
        self._clients: dict[ProviderId, Optional[AsyncOpenAI]] = {}

    def get_client(self, provider: ProviderId) -> Optional[AsyncOpenAI]:
        if provider in self._clients:
            return self._clients[provider]

        settings = get_settings()
        if provider == "gemini":
            api_key = settings.resolve_gemini_api_key()
            base_url = settings.GEMINI_BASE_URL
        else:
            api_key = settings.resolve_api_key()
            base_url = settings.LLM_BASE_URL

        client = (
            AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=float(settings.LLM_TIMEOUT_SECONDS),
            )
            if api_key
            else None
        )
        self._clients[provider] = client
        return client

    def is_provider_configured(self, provider: ProviderId) -> bool:
        return self.get_client(provider) is not None


def build_chat_kwargs(
    spec: ModelSpec,
    messages: list[dict[str, str]],
    *,
    reasoning_effort: str = "low",
    thinking_enabled: bool = True,
) -> dict[str, Any]:
    """根据 Provider 特性组装 OpenAI 兼容请求参数，避免传错厂商私有字段。"""
    kwargs: dict[str, Any] = {
        "model": spec.api_model,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    if spec.provider == "deepseek":
        kwargs["extra_body"] = {
            "thinking": {"type": "enabled" if thinking_enabled else "disabled"}
        }
        if thinking_enabled:
            kwargs["reasoning_effort"] = reasoning_effort
        else:
            kwargs["temperature"] = 0.3
    elif spec.provider == "gemini":
        # Gemini OpenAI 兼容端点通过标准 reasoning_effort 控制思考强度，不接受 DeepSeek 的 extra_body.thinking
        if thinking_enabled:
            kwargs["reasoning_effort"] = reasoning_effort
        else:
            kwargs["temperature"] = 0.3
    return kwargs


_global_provider_pool: Optional[ProviderClientPool] = None


def get_provider_pool() -> ProviderClientPool:
    global _global_provider_pool
    if _global_provider_pool is None:
        _global_provider_pool = ProviderClientPool()
    return _global_provider_pool


def list_available_models() -> list[dict[str, Any]]:
    settings = get_settings()
    pool = get_provider_pool()
    default_id = settings.LLM_MODEL
    return [
        {
            "id": spec.id,
            "provider": spec.provider,
            "label_zh": spec.label_zh,
            "description": spec.description,
            "available": pool.is_provider_configured(spec.provider),
            "is_default": spec.id == default_id,
        }
        for spec in MODEL_REGISTRY.values()
    ]
