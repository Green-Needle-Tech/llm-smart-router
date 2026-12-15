"""OpenRouter provider adapter: request translation, streaming, retries."""
from __future__ import annotations

import contextlib
from typing import Any

import httpx

from app.routing.fallback import FallbackExecutor

from .base import ProviderAdapter


class OpenRouterAdapter(ProviderAdapter):
    """OpenRouter API adapter with streaming pass-through and fallback."""

    def __init__(self, config, api_key: str):
        self.config = config
        self.api_key = api_key
        connect_timeout = getattr(config.provider, "connect_timeout_seconds", 10)
        self.http = httpx.AsyncClient(
            http2=True,
            timeout=httpx.Timeout(
                config.provider.timeout_seconds,
                connect=connect_timeout,
            ),
            limits=httpx.Limits(
                max_connections=100,
                max_keepalive_connections=20,
                keepalive_expiry=30,
            ),
        )
        self._fallback_executor = FallbackExecutor(config, self.http)
        self._pricing: dict[str, dict] = {}
        self._max_tokens: dict[str, int] = {}  # model_id → max_completion_tokens
        self._context_lengths: dict[str, int] = {}  # model_id → context_length

    def update_config(self, config) -> None:
        """Apply hot-reloaded configuration to adapter and fallback executor."""
        self.config = config
        self._fallback_executor.config = config

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.config.provider.headers,
        }

    async def chat_completion(
        self,
        payload: dict[str, Any],
        fallback_models: list[str] | None = None,
        *,
        stream: bool = False,
        base_url: str | None = None,
        api_key: str | None = None,
        deadline: float | None = None,
        payload_adapter=None,
        skip_models: set[str] | None = None,
        primary_effort: str | None = None,
        fallback_efforts: list[str | None] | None = None,
    ) -> tuple[dict | None, httpx.Response | None, str, bool, str | None]:
        """Execute a chat completion with fallback chain.

        When base_url is provided, it overrides the adapter's default provider
        base_url for this call. This enables per-tier custom providers.
        When api_key is provided, it overrides the adapter's default key.
        When deadline is provided (an absolute time.monotonic() value), the
        whole fallback chain is bounded by it — see FallbackExecutor.
        When payload_adapter is provided, it is invoked per candidate model
        to adapt model-specific fields (max_tokens, reasoning, cache_control).
        When skip_models is provided, those models are skipped in the chain.
        """
        primary_model = payload.get("model", "")
        fallbacks = fallback_models or []
        effective_key = api_key or self.api_key
        effective_headers = {
            "Authorization": f"Bearer {effective_key}",
            "Content-Type": "application/json",
            **self.config.provider.headers,
        }
        return await self._fallback_executor.execute_with_fallback(
            primary_model=primary_model,
            fallback_models=fallbacks,
            payload=payload,
            headers=effective_headers,
            stream=stream,
            base_url=base_url,
            deadline=deadline,
            payload_adapter=payload_adapter,
            skip_models=skip_models,
            primary_effort=primary_effort,
            fallback_efforts=fallback_efforts,
        )

    async def list_models(self) -> list[dict]:
        """Fetch model list from OpenRouter."""
        try:
            resp = await self.http.get(
                f"{self.config.provider.base_url}/models",
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            models = data.get("data", [])
            # Cache pricing, max_completion_tokens, and context_length
            for m in models:
                mid = m.get("id", "")
                if not mid:
                    continue
                pricing = m.get("pricing", {})
                if pricing:
                    self._pricing[mid] = {
                        "prompt": float(pricing.get("prompt", 0) or 0),
                        "completion": float(pricing.get("completion", 0) or 0),
                    }
                # Cache max_completion_tokens and context_length from top_provider / root
                top = m.get("top_provider") or {}
                mct = top.get("max_completion_tokens")
                if mct is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        self._max_tokens[mid] = int(mct)
                ctx = top.get("context_length") or m.get("context_length")
                if ctx is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        ctx_int = int(ctx)
                        if ctx_int > 0:
                            self._context_lengths[mid] = ctx_int
            return models
        except Exception:
            return []

    def get_pricing(self, model: str) -> dict | None:
        """Get cached pricing for a model."""
        return self._pricing.get(model)

    def get_max_completion_tokens(self, model: str) -> int | None:
        """Get cached max_completion_tokens for a model from OpenRouter."""
        return self._max_tokens.get(model)

    def get_context_length(self, model: str) -> int | None:
        """Get cached context_length for a model from OpenRouter."""
        return self._context_lengths.get(model)

    def get_all_max_tokens(self) -> dict[str, int]:
        """Return the full max_completion_tokens cache."""
        return dict(self._max_tokens)

    def estimate_cost(
        self, model: str, prompt_tokens: int, completion_tokens: int
    ) -> float | None:
        """Estimate cost in USD for a request."""
        pricing = self.get_pricing(model)
        if pricing is None:
            return None
        cost = (prompt_tokens * pricing["prompt"]) + (completion_tokens * pricing["completion"])
        return round(cost, 6)

    async def close(self) -> None:
        await self.http.aclose()
