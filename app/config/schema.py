"""Pydantic models mirroring settings.json structure."""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

_SK_OR_KEY_RE = re.compile(r'"sk-or-[A-Za-z0-9_-]+"')
_SK_KEY_RE = re.compile(r'"sk-[A-Za-z0-9]{20,}"')


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    request_timeout_seconds: int = 600
    max_body_bytes: int = 33_554_432
    max_messages: int = 2_000
    max_message_text_bytes: int = 2_097_152
    max_tools: int = 256
    max_tool_schema_bytes: int = 131_072
    max_max_tokens: int = 524_288


class AuthConfig(BaseModel):
    enabled: bool = True
    header: str = "Authorization"
    allow_anonymous_health: bool = True


class PromptCachingConfig(BaseModel):
    """Provider-side prompt (KV) cache optimization via OpenRouter."""
    enabled: bool = True
    # Forward the router session_id upstream so OpenRouter provider
    # sticky routing keeps the conversation on one warm provider cache.
    forward_session_id: bool = True
    # Auto-inject cache_control breakpoints for Anthropic/Qwen routes.
    inject_cache_control: bool = True
    # Anthropic cache breakpoint TTL: "5m" (default) or "1h" (2x write cost).
    anthropic_ttl: str = "5m"
    # Approximate minimum stable-prefix tokens worth anchoring.
    min_tokens: int = 1024


class CustomGuardrailSchema(BaseModel):
    """Opt-in custom LLM guardrail (TypeSafe question, input path) — disabled by default.

    The guardrail question is fully defined here; no code changes needed:
    question_type (noul/choice/score), question_id, prompt (instructions),
    criteria, and rejection_message are all settings-driven.
    """
    enabled: bool = False
    model: str = "typesafe/jev-1.13.0"
    base_url: str = "https://api.typesafe.ai/v1"
    api_key_env: str = "TYPESAFE_API_KEY"
    timeout_seconds: int = 10
    # "pass" (fail-open) | "reject" (fail-closed) on evaluation errors
    on_error: str = "pass"
    # Decision threshold: P(yes) >= yes_threshold -> pass. Default 0.5.
    yes_threshold: float = 0.5
    max_payload_chars: int = 8000
    # "all" (system + history + user, budgeted) | "last_user" (only the last
    # user message) | "conversation" (all non-system messages — recommended
    # for topic-scope guardrails: keeps topic visible for short follow-ups).
    payload_scope: str = "all"
    # Question id used in the systemone request/response map.
    question_id: str = "guardrail"
    # "noul" (P(yes) in [0,1]) | "choice" (P of "yes" option) | "score" (normalized)
    question_type: str = "noul"
    prompt: str = ""
    # Criteria shape: noul -> {"true":..,"false":..}; choice -> {opt:..}; score -> [levels]
    criteria: dict | list | None = None
    # Custom client-facing rejection message; supports "{reason}". Empty -> default.
    rejection_message: str = ""
    # Delivery mode: "reply" (HTTP 200 assistant reply) | "error" (HTTP 400 error envelope)
    rejection_delivery: str = "reply"
    prompt_file: str | None = None
    # Short follow-up bypass (v2.30.0): short follow-up turns (confirmations,
    # short instructions) with prior non-system history skip the decision call.
    skip_short_followups: bool = True
    short_followup_max_chars: int = 120


class GuardrailsConfig(BaseModel):
    """LLM guardrails: input injection detection + output secret/PII masking."""
    input_enabled: bool = True
    # "log" — monitor only | "block" — reject request | "tag" — log + annotate
    input_action: str = "log"
    # Block requests with findings at/above this severity ("HIGH" or "CRITICAL")
    block_on_severity: str = "HIGH"
    output_enabled: bool = True
    # "mask" — replace secrets with ***REDACTED*** | "log" | "block"
    output_action: str = "mask"
    # Invisible text detection (input) — detect zero-width/format chars
    invisible_text_detection: bool = True
    # PII masking (output) — mask email, phone, SSN, credit card
    pii_masking_enabled: bool = True
    # PII masking (input) — mask emails in input before forwarding upstream
    # prevents upstream provider guardrails (e.g. OpenRouter) from flagging emails
    input_pii_masking_enabled: bool = True
    # Banned substrings (input) — configurable list, case-insensitive
    banned_substrings: list[str] = Field(default_factory=list)
    # Refusal detection (output) — log-only monitoring, never blocks
    refusal_detection: bool = True
    # Malicious URL detection (output) — detect/mask exfil domains
    malicious_url_detection: bool = True
    # System prompt leak detection (output) — fuzzy match response vs fragments
    system_prompt_leak_detection: bool = False
    # Fragments of system prompts to check against (hot-reloadable)
    system_prompt_fragments: list[str] = Field(default_factory=list)
    # Fuzzy similarity threshold (0.0-1.0; higher = fewer false positives)
    system_prompt_leak_threshold: float = 0.85
    # Homoglyph normalization (input) — normalize Cyrillic/Greek lookalikes before scan
    homoglyph_normalization: bool = True
    # Obfuscation detection (input) — Hex, URL-encoding (Base64 removed v2.13.0)
    obfuscation_detection: bool = True
    # Opt-in custom LLM guardrail (typesafe yes/no decision, per-agent)
    custom: CustomGuardrailSchema = Field(default_factory=CustomGuardrailSchema)


class PrivacyConfig(BaseModel):
    """IP redaction & re-hydration privacy middleware."""
    enabled: bool = True
    # SQLite database file for session-scoped IP↔placeholder mappings.
    db_path: str = "/data/ip_redaction.db"
    # Purge mapping records older than this many hours (background job).
    retention_hours: float = 24.0
    # How often the purge job runs, in seconds.
    purge_interval_seconds: float = 3600.0


class ProviderConfig(BaseModel):
    name: str = "openrouter"
    base_url: str = "https://openrouter.ai/api/v1"
    timeout_seconds: int = 120
    connect_timeout_seconds: int = 10
    max_retries: int = 2
    retry_backoff_seconds: float = 1.5
    retry_on_status: list[int] = Field(
        default_factory=lambda: [408, 429, 500, 502, 503, 504, 520, 522, 524, 529]
    )
    headers: dict[str, str] = Field(default_factory=dict)
    pricing_refresh_seconds: int = 21600
    prompt_caching: PromptCachingConfig = Field(default_factory=PromptCachingConfig)
    # Context window (in tokens) advertised to connected agents.
    # Used by agent onboarding/config scripts to set client-side context_length.
    # Default: 1,000,000 (1M tokens — matches OpenRouter long-context models).
    context_window: int = 1_000_000
    # Models that reject `reasoning: {"enabled": false}` with a 400
    # ("Reasoning is mandatory for this endpoint and cannot be disabled").
    # For these models the router strips a client-supplied reasoning disable
    # before forwarding upstream, so auxiliary calls (title generation etc.)
    # don't burn retries and fall back unnecessarily.
    reasoning_mandatory_models: list[str] = Field(
        default_factory=lambda: ["z-ai/glm-5.3", "z-ai/glm-5.3-flash"]
    )
    # --- Stall / hang detection (v2.19.0) -------------------------------
    # httpx's `timeout` is a PER-OPERATION read timeout whose clock resets on
    # every byte received.  A model that trickles one token every few seconds
    # therefore streams forever without ever tripping it.  These three settings
    # add the missing deadlines.
    #
    # Max seconds to wait for the FIRST SSE byte from upstream.  Nothing has
    # been sent to the client yet at this point, so a breach can be recovered
    # transparently by restreaming from a higher tier.  0 disables.
    stream_first_token_timeout_seconds: int = 90
    # Max seconds of silence BETWEEN SSE chunks once streaming has started.
    # 0 disables.
    stream_idle_timeout_seconds: int = 120
    # Hard wall-clock budget for one client request across the WHOLE fallback
    # chain.  Prevents 3 x timeout_seconds of cumulative hanging.  0 disables.
    request_deadline_seconds: int = 900


class DigestConfig(BaseModel):
    system_chars: int = 500
    tail_chars: int = 2000
    include_tool_names: bool = True
    include_context_summary: bool = True
    strip_scaffolding: bool = True
    learn_common_prefix: bool = True
    prefix_samples: int = 20
    min_prefix_chars: int = 200
    strip_sections_enabled: bool = True
    strip_sections: list[str] = Field(default_factory=list)
    keep_sections: list[str] = Field(default_factory=list)
    delimit_untrusted: bool = True
    injection_guard: bool = True


class ClassificationCacheConfig(BaseModel):
    enabled: bool = True
    ttl_seconds: int = 3600
    max_entries: int = 10000


class TierPrefixConfig(BaseModel):
    """Tier-prefix session pinning: detect a tier label (L1-L5) at the
    start of the first user prompt and pin the session to that tier
    without calling the classifier LLM."""
    enabled: bool = True
    # Regex pattern for the tier prefix. Must capture the level in group 1.
    # Default: "L1".."L5" optionally followed by whitespace/punctuation.
    pattern: str = r"^(L[1-5])(?=$|[\s:.\-])[\s:.\-]*"
    # When True, strips the matched prefix from the user message before
    # forwarding upstream. Only strips if there is remaining content.
    strip_prefix: bool = True


class ClassificationConfig(BaseModel):
    enabled: bool = True
    model: str = "mistralai/mistral-small-3.2-24b-instruct"
    temperature: float = 0
    max_tokens: int = 60
    timeout_seconds: int = 8
    default_level: str = "L3"
    unknown_level: str = "L1"
    min_confidence: float = 0.5
    low_confidence_action: str = "escalate"
    prompt_file: str = "/app/config/prompts/classifier.txt"
    rubric_version: str = "v1"
    # Custom provider for classifier (optional — overrides global provider)
    base_url: str | None = None
    # Environment variable name holding the API key for the classifier.
    api_key_env: str | None = None
    # Provider mode: "chat" (OpenAI chat completions) or "decisions"
    # (structured decision models — OpenRouter /api/alpha/decisions or
    # TypeSafe direct /v1/systemone, e.g. typesafe/jev-1.13).
    provider_mode: str = "chat"
    # For provider_mode="decisions": tier option -> rubric description sent as
    # choice criteria. Empty dict = use built-in default tier criteria.
    tier_criteria: dict[str, str] = Field(default_factory=dict)
    digest: DigestConfig = Field(default_factory=DigestConfig)
    cache: ClassificationCacheConfig = Field(default_factory=ClassificationCacheConfig)
    tier_prefix: TierPrefixConfig = Field(default_factory=TierPrefixConfig)


class EscalationConfig(BaseModel):
    enabled: bool = True
    threshold: int = 3
    decay_per_turn: int = 1
    cooldown_turns: int = 3
    max_escalations_per_session: int = 2
    never_downgrade: bool = True
    respect_max_level: bool = True
    explicit_signals_enabled: bool = True
    free_signals_enabled: bool = True
    signal_weights: dict[str, int] = Field(default_factory=lambda: {
        "repair_language": 3,
        "tool_error_loop": 3,
        "deep_keywords": 2,
        "context_growth": 2,
        "truncation": 2,
        "degenerate_response": 2,
        "turn_depth": 1,
        "code_volume_growth": 1,
        "upstream_failure": 3,
    })
    escalate_after_turns: int = 12
    escalate_on_context_growth_tokens: int = 24000
    huge_context_hard_override: bool = True
    shadow_classify_every_n_turns: int | None = None
    reclassify_every_n_turns: int | None = None
    retry_on_failure: bool = False
    retry_on_failure_max_per_session: int = 2


class SessionConfig(BaseModel):
    enabled: bool = True
    backend: str = "memory"
    id_header: str = "X-Session-Id"
    use_user_field: bool = False
    fingerprint_fallback: bool = True
    fingerprint_salt: str = ""
    fingerprint_strip_patterns: list[str] = Field(default_factory=list)
    on_unidentifiable: str = "classify"
    # When True, session IDs from headers/body/user field are namespaced via
    # HMAC-SHA256 with the API key identity, preventing cross-tenant collision.
    # Requires SESSION_NAMESPACE_SECRET env var for full security.
    namespace_by_api_key: bool = False
    idle_ttl_seconds: int = 7200
    max_ttl_seconds: int = 86400
    max_turns: int | None = None
    max_sessions: int = 50000
    max_provisional_turns: int = 3
    lock_wait_ms: int = 5000
    lock_reservation_seconds: int = 30
    # Behavior when tier→model mapping changes in settings.json:
    #   "keep_level" — keep the session's pinned LEVEL, but re-resolve the
    #                  MODEL from the live config on every turn (default;
    #                  tier model changes apply to existing sessions).
    #   "keep_pin"   — keep both level and model exactly as pinned (frozen;
    #                  tier model changes apply to new sessions only).
    on_config_change: str = "keep_level"
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)


class HeuristicRule(BaseModel):
    name: str
    when: str
    level: str
    stop: bool = False


class HeuristicsConfig(BaseModel):
    enabled: bool = True
    measure: str = "task_payload"
    huge_context_tokens: int = 32000
    rules: list[HeuristicRule] = Field(default_factory=list)


VALID_EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh")
DEFAULT_EFFORT_LEVEL = "medium"


def _normalize_effort(v: str | None) -> str | None:
    """Validate and normalize an AI model reasoning effort level."""
    if v is None:
        return None
    if not isinstance(v, str):
        raise ValueError(f"effort must be a string, got {type(v).__name__}")
    norm = v.strip().lower()
    if not norm:
        return None
    if norm not in VALID_EFFORT_LEVELS:
        allowed = ", ".join(VALID_EFFORT_LEVELS)
        raise ValueError(f"Invalid effort level '{v}'. Allowed values: {allowed}")
    return norm


class FallbackModelConfig(BaseModel):
    """Per-fallback model entry with optional reasoning effort override."""
    model: str
    effort: str | None = None

    @field_validator("effort", mode="before")
    @classmethod
    def _validate_effort(cls, v: str | None) -> str | None:
        return _normalize_effort(v)


class TierConfig(BaseModel):
    label: str
    model: str
    # Reasoning effort sent to the upstream provider for this tier's primary
    # model (and inherited by fallbacks unless overridden). Defaults to "medium".
    effort: str = DEFAULT_EFFORT_LEVEL
    fallbacks: list[str | FallbackModelConfig] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    max_cost_per_request_usd: float = 1.0
    # "auto" = detect from OpenRouter /v1/models API (max_completion_tokens)
    # int  = use this fixed cap
    # unset/None = inherit from params or provider default
    max_tokens: int | str = "auto"
    # Custom provider configuration (optional — overrides global provider)
    # When set, the tier uses this base URL instead of settings.provider.base_url
    base_url: str | None = None
    # Environment variable name holding the API key for this tier.
    # When set, the actual key is read from os.environ at request time.
    api_key_env: str | None = None

    @field_validator("effort", mode="before")
    @classmethod
    def _validate_effort(cls, v: str | None) -> str:
        norm = _normalize_effort(v)
        return norm if norm is not None else DEFAULT_EFFORT_LEVEL

    def fallback_model_ids(self) -> list[str]:
        """Return fallback model IDs as plain strings."""
        return [
            fb.model if isinstance(fb, FallbackModelConfig) else fb
            for fb in self.fallbacks
        ]

    def fallback_specs(self) -> list[tuple[str, str]]:
        """Return (model_id, effective_effort) pairs for each fallback."""
        specs: list[tuple[str, str]] = []
        for fb in self.fallbacks:
            if isinstance(fb, FallbackModelConfig):
                specs.append((fb.model, fb.effort or self.effort))
            else:
                specs.append((fb, self.effort))
        return specs


class RoutingConfig(BaseModel):
    allow_passthrough: bool = False
    allow_client_overrides: bool = False
    passthrough_model_allowlist: list[str] = Field(default_factory=list)
    expose_upstream_models: bool = True
    global_max_level: str = "L4"
    global_min_level: str = "L1"
    L1: TierConfig = Field(default_factory=lambda: TierConfig(label="trivial", model=""))
    L2: TierConfig = Field(default_factory=lambda: TierConfig(label="easy", model=""))
    L3: TierConfig = Field(default_factory=lambda: TierConfig(label="medium", model=""))
    L4: TierConfig = Field(default_factory=lambda: TierConfig(label="hard", model=""))
    L5: TierConfig = Field(default_factory=lambda: TierConfig(label="extreme", model=""))

    def get_tier(self, level: str) -> TierConfig:
        return getattr(self, level)

    def get_model(self, level: str) -> str:
        return self.get_tier(level).model

    def get_effort(self, level: str) -> str:
        """Return the tier's configured reasoning effort (default: 'medium')."""
        return self.get_tier(level).effort

    def get_fallbacks(self, level: str) -> list[str]:
        return self.get_tier(level).fallback_model_ids()

    def get_fallback_specs(self, level: str) -> list[tuple[str, str]]:
        """Return (model_id, effort) pairs for the tier's fallback chain."""
        return self.get_tier(level).fallback_specs()

    def get_params(self, level: str) -> dict[str, Any]:
        return self.get_tier(level).params

    def get_max_tokens(self, level: str) -> int | str:
        """Return the tier's max_tokens setting ('auto' or int)."""
        return self.get_tier(level).max_tokens


class BudgetConfig(BaseModel):
    enabled: bool = False
    daily_limit_usd: float = 25.0
    on_exceeded: str = "downgrade"
    downgrade_to: str = "L2"


class TemporalAwarenessConfig(BaseModel):
    enabled: bool = False
    default_timezone: str = "UTC"  # IANA Time Zone Database format, e.g., "America/New_York"
    strategy: str = "replace"  # "replace" or "context_block"


class TokenTrackingConfig(BaseModel):
    """Per-session cumulative token usage tracking and postfix display."""
    # When enabled, accumulates input/output tokens per tier across a session
    # and appends a summary to the response postfix.
    enabled: bool = True
    # Include the token summary in the response postfix.
    # When false, tokens are still accumulated on the pin but not displayed.
    show_in_postfix: bool = True


class TelemetryConfig(BaseModel):
    log_level: str = "INFO"
    log_format: str = "json"
    log_prompts: bool = False
    log_prompt_hash: bool = True
    include_metadata_in_body: bool = False
    metrics_enabled: bool = True
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    temporal_awareness: TemporalAwarenessConfig = Field(default_factory=TemporalAwarenessConfig)
    token_tracking: TokenTrackingConfig = Field(default_factory=TokenTrackingConfig)


class Settings(BaseModel):
    version: int = 1
    server: ServerConfig = Field(default_factory=ServerConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    heuristics: HeuristicsConfig = Field(default_factory=HeuristicsConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)

    @model_validator(mode="after")
    def validate_no_secrets(self) -> Settings:
        """Reject any value matching sk-* or sk-or-* patterns."""
        raw = json.dumps(self.model_dump())
        if _SK_OR_KEY_RE.search(raw):
            raise ValueError("settings.json must not contain API keys (sk-or-* pattern detected)")
        if _SK_KEY_RE.search(raw):
            raise ValueError("settings.json must not contain API keys (sk-* pattern detected)")
        return self

    @model_validator(mode="after")
    def validate_memory_workers(self) -> Settings:
        """Memory backend with WORKERS > 1 is rejected at startup in loader."""
        return self
