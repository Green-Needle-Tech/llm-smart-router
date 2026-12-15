"""Tests for per-tier and per-model AI reasoning effort configuration and forwarding."""
from __future__ import annotations

import json

import httpx
import pytest
import respx
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.config.loader import ConfigManager
from app.config.schema import FallbackModelConfig, Settings, TierConfig
from app.main import create_app
from app.providers.reasoning import apply_effort_to_payload, effective_effort_for_model
from app.routing.fallback import FallbackExecutor

UPSTREAM_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
AUTH = {"Authorization": "Bearer test-router-key"}


# ============================================================================
# 1. Schema & Default Effort ("medium")
# ============================================================================

def test_tier_effort_defaults_to_medium_when_omitted():
    tier = TierConfig(label="routine", model="z-ai/glm-5.3-flash")
    assert tier.effort == "medium"

    tier_none = TierConfig(label="routine", model="z-ai/glm-5.3-flash", effort=None)
    assert tier_none.effort == "medium"

    tier_blank = TierConfig(label="routine", model="z-ai/glm-5.3-flash", effort="   ")
    assert tier_blank.effort == "medium"


def test_tier_effort_normalizes_and_validates():
    tier = TierConfig(label="advanced", model="z-ai/glm-5.3", effort=" HIGH ")
    assert tier.effort == "high"

    with pytest.raises(ValidationError):
        TierConfig(label="bad", model="z-ai/glm-5.3", effort="ultra")

    with pytest.raises(ValidationError):
        FallbackModelConfig(model="openai/gpt-5.6-luna", effort="turbo")


def test_tier_fallbacks_mixed_strings_and_objects():
    tier = TierConfig(
        label="advanced",
        model="z-ai/glm-5.3",
        effort="high",
        fallbacks=[
            "z-ai/glm-5.2",
            {"model": "openai/gpt-5.6-luna", "effort": "low"},
            {"model": "anthropic/claude-opus-5"},
        ],
    )
    assert tier.fallback_model_ids() == [
        "z-ai/glm-5.2",
        "openai/gpt-5.6-luna",
        "anthropic/claude-opus-5",
    ]
    assert tier.fallback_specs() == [
        ("z-ai/glm-5.2", "high"),
        ("openai/gpt-5.6-luna", "low"),
        ("anthropic/claude-opus-5", "high"),
    ]


# ============================================================================
# 2. Wire Format, Precedence & Mandatory-Reasoning Protection
# ============================================================================

def test_apply_effort_openrouter_overrides_client_and_preserves_exclude():
    payload = {
        "model": "z-ai/glm-5.3",
        "reasoning": {"effort": "low", "enabled": False, "exclude": True},
        "reasoning_effort": "minimal",
    }
    applied = apply_effort_to_payload(
        payload,
        model="z-ai/glm-5.3",
        effort="high",
        base_url="https://openrouter.ai/api/v1",
        mandatory_models=["z-ai/glm-5.3"],
    )
    assert applied == "high"
    assert payload["reasoning"] == {"effort": "high", "exclude": True}
    assert "reasoning_effort" not in payload


def test_apply_effort_openai_direct_uses_reasoning_effort():
    payload = {"model": "o3-mini", "reasoning": {"effort": "low"}}
    applied = apply_effort_to_payload(
        payload,
        model="o3-mini",
        effort="xhigh",
        base_url="https://api.openai.com/v1",
        mandatory_models=[],
    )
    assert applied == "xhigh"
    assert payload["reasoning_effort"] == "xhigh"
    assert "reasoning" not in payload


def test_apply_effort_none_suppressed_on_mandatory_models():
    payload = {"model": "z-ai/glm-5.3", "reasoning": {"enabled": False}}
    applied = apply_effort_to_payload(
        payload,
        model="z-ai/glm-5.3",
        effort="none",
        base_url="https://openrouter.ai/api/v1",
        mandatory_models=["z-ai/glm-5.3"],
    )
    assert applied is None
    assert "reasoning" not in payload
    assert "reasoning_effort" not in payload
    assert effective_effort_for_model("z-ai/glm-5.3", "none", ["z-ai/glm-5.3"]) is None

    # Non-mandatory model DOES receive effort="none"
    payload2 = {"model": "openai/gpt-5.6-luna"}
    applied2 = apply_effort_to_payload(
        payload2,
        model="openai/gpt-5.6-luna",
        effort="none",
        base_url="https://openrouter.ai/api/v1",
        mandatory_models=["z-ai/glm-5.3"],
    )
    assert applied2 == "none"
    assert payload2["reasoning"] == {"effort": "none"}


# ============================================================================
# 3. FallbackExecutor Per-Model Effort Switching
# ============================================================================

@pytest.mark.asyncio
async def test_fallback_executor_applies_per_model_effort():
    settings = Settings()
    settings.provider.max_retries = 0
    settings.provider.retry_backoff_seconds = 0

    seen_payloads: list[dict] = []

    with respx.mock(assert_all_called=False) as rmock:
        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen_payloads.append(body)
            if body["model"] == "z-ai/glm-5.3":
                return httpx.Response(503, json={"error": "primary overloaded"})
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-fb",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )

        rmock.post(UPSTREAM_URL).mock(side_effect=_handler)

        async with httpx.AsyncClient() as http:
            executor = FallbackExecutor(settings, http)
            data, _, model_used, fb_used, err = await executor.execute_with_fallback(
                primary_model="z-ai/glm-5.3",
                fallback_models=["openai/gpt-5.6-luna"],
                payload={"messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": "Bearer key"},
                primary_effort="high",
                fallback_efforts=["low"],
            )

    assert err is None
    assert data is not None
    assert model_used == "openai/gpt-5.6-luna"
    assert fb_used is True
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["model"] == "z-ai/glm-5.3"
    assert seen_payloads[0]["reasoning"] == {"effort": "high"}
    assert seen_payloads[1]["model"] == "openai/gpt-5.6-luna"
    assert seen_payloads[1]["reasoning"] == {"effort": "low"}


# ============================================================================
# 4. Full App Integration: Default Medium, Tier Effort, Fallback Override, Header
# ============================================================================

@pytest.mark.asyncio
async def test_full_app_tier_and_fallback_effort_headers_and_models(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setenv("ROUTER_API_KEY", "test-router-key")
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")

    cfg_path = tmp_path / "settings.json"
    cfg_data = {
        "auth": {"enabled": True},
        "provider": {
            "base_url": "https://openrouter.ai/api/v1",
            "max_retries": 0,
            "retry_backoff_seconds": 0,
            "reasoning_mandatory_models": ["z-ai/glm-5.3"],
        },
        "routing": {
            "global_max_level": "L5",
            "L1": {"label": "trivial", "model": "z-ai/glm-5.3-flash"},  # effort omitted -> "medium"
            "L2": {"label": "routine", "model": "z-ai/glm-5.3-flash", "effort": "low"},
            "L3": {"label": "intermediate", "model": "z-ai/glm-5.3", "effort": "medium"},
            "L4": {
                "label": "advanced",
                "model": "z-ai/glm-5.3",
                "effort": "high",
                "fallbacks": [{"model": "openai/gpt-5.6-luna", "effort": "minimal"}],
            },
            "L5": {"label": "expert", "model": "anthropic/claude-opus-5", "effort": "xhigh"},
        },
        "telemetry": {
            "privacy": {"enabled": False},
            "guardrails": {"input_enabled": False, "output_enabled": False},
            "temporal_awareness": {"enabled": False},
        },
    }
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    monkeypatch.setenv("SETTINGS_PATH", str(cfg_path))

    seen: list[dict] = []

    with respx.mock(assert_all_called=False) as rmock:
        rmock.get(MODELS_URL).mock(return_value=httpx.Response(200, json={"data": []}))

        def _chat_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen.append(body)
            if body["model"] == "z-ai/glm-5.3" and "FAIL_PRIMARY" in body["messages"][-1]["content"]:
                return httpx.Response(503, json={"error": "down"})
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )

        rmock.post(UPSTREAM_URL).mock(side_effect=_chat_handler)

        app = create_app()
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                # 1. /v1/models cleanly exposes string model IDs for object fallbacks
                rm = await ac.get("/v1/models", headers=AUTH)
                assert rm.status_code == 200
                model_ids = {m["id"] for m in rm.json()["data"]}
                assert "openai/gpt-5.6-luna" in model_ids

                # 2. L1 omits effort in settings.json -> defaults to "medium", overrides client "low"
                r1 = await ac.post(
                    "/v1/chat/completions",
                    headers={**AUTH, "X-Session-Id": "s-l1"},
                    json={
                        "model": "smart-router/L1",
                        "reasoning": {"effort": "low"},
                        "messages": [{"role": "user", "content": "hi"}],
                        "router": {"include_metadata": True},
                    },
                )
                assert r1.status_code == 200
                assert r1.headers["X-Router-Effort"] == "medium"
                assert r1.json()["router"]["effort"] == "medium"
                assert seen[-1]["reasoning"] == {"effort": "medium"}

                # 3. L4 primary fails -> fallback openai/gpt-5.6-luna gets its own "minimal" effort
                r4 = await ac.post(
                    "/v1/chat/completions",
                    headers={**AUTH, "X-Session-Id": "s-l4-fb"},
                    json={
                        "model": "smart-router/L4",
                        "messages": [{"role": "user", "content": "FAIL_PRIMARY test"}],
                    },
                )
                assert r4.status_code == 200
                assert r4.headers["X-Router-Fallback-Used"] == "true"
                assert r4.headers["X-Router-Effort"] == "minimal"
                assert seen[-2]["model"] == "z-ai/glm-5.3"
                assert seen[-2]["reasoning"] == {"effort": "high"}
                assert seen[-1]["model"] == "openai/gpt-5.6-luna"
                assert seen[-1]["reasoning"] == {"effort": "minimal"}

                # 4. Hot-reload L1 effort from default "medium" -> "high" applies on Turn 2 of pinned session
                cfg_data["routing"]["L1"]["effort"] = "high"
                cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
                cm: ConfigManager = app.state.config
                cm.reload()

                r1_t2 = await ac.post(
                    "/v1/chat/completions",
                    headers={**AUTH, "X-Session-Id": "s-l1"},
                    json={
                        "model": "smart-router",
                        "messages": [{"role": "user", "content": "follow up"}],
                    },
                )
                assert r1_t2.status_code == 200
                assert r1_t2.headers["X-Router-Effort"] == "high"
                assert seen[-1]["reasoning"] == {"effort": "high"}
