"""Upstream reasoning effort wire-format formatting and mandatory-model safety."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def is_openai_direct_url(base_url: str | None) -> bool:
    """Return True when the upstream base URL targets OpenAI directly."""
    return "api.openai.com" in (base_url or "").lower()


def effective_effort_for_model(
    model: str,
    effort: str | None,
    mandatory_models: Sequence[str] | None = None,
) -> str | None:
    """Return the effort actually sent for ``model``, or None if suppressed.

    Models listed in ``provider.reasoning_mandatory_models`` hard-400 when
    reasoning is disabled (``effort: "none"`` or ``enabled: false``), so
    ``"none"`` is suppressed for those models.
    """
    if not effort:
        return None
    norm = effort.strip().lower()
    if not norm:
        return None
    if norm == "none" and mandatory_models and model in mandatory_models:
        return None
    return norm


def apply_effort_to_payload(
    payload: dict[str, Any],
    *,
    model: str,
    effort: str | None,
    base_url: str | None = None,
    mandatory_models: Sequence[str] | None = None,
) -> str | None:
    """Apply per-model reasoning effort to ``payload`` in place.

    - Tier/model ``effort`` overrides any client-supplied effort.
    - OpenRouter (default): sets ``payload["reasoning"]["effort"] = effort``
      (preserving non-conflicting client keys such as ``exclude``) and strips
      conflicting ``reasoning_effort`` or ``reasoning["enabled"] = False``.
    - Direct OpenAI (``api.openai.com`` in ``base_url``): sets top-level
      ``payload["reasoning_effort"] = effort`` and removes ``payload["reasoning"]``.
    - ``reasoning_mandatory_models`` guard: never sends ``effort: "none"`` or
      ``reasoning: {"enabled": false}`` to a mandatory-reasoning model.

    Returns the effective effort applied, or ``None`` if no effort was sent.
    """
    mandatory = mandatory_models or ()
    is_mandatory = model in mandatory

    if effort is None or not str(effort).strip():
        # No tier/model effort configured (e.g. minimal test mocks): still
        # enforce reasoning_mandatory_models protection on client payloads.
        if is_mandatory:
            reasoning = payload.get("reasoning")
            if isinstance(reasoning, dict) and (
                reasoning.get("enabled") is False or reasoning.get("effort") == "none"
            ):
                del payload["reasoning"]
            if payload.get("reasoning_effort") == "none":
                del payload["reasoning_effort"]
        return None

    norm = str(effort).strip().lower()

    # Never send effort="none" or enabled=False to reasoning-mandatory models.
    if is_mandatory and norm == "none":
        payload.pop("reasoning", None)
        payload.pop("reasoning_effort", None)
        return None

    if is_openai_direct_url(base_url):
        payload.pop("reasoning", None)
        payload["reasoning_effort"] = norm
        return norm

    # OpenRouter unified reasoning format: reasoning: {"effort": "<level>"}
    payload.pop("reasoning_effort", None)
    existing = payload.get("reasoning")
    if isinstance(existing, dict):
        merged = {k: v for k, v in existing.items() if k != "enabled"}
        merged["effort"] = norm
        payload["reasoning"] = merged
    else:
        payload["reasoning"] = {"effort": norm}
    return norm
