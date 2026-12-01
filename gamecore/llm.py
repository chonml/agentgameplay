"""Claude client for structured decisions.

One method, ``ask``: send a stable cached system prompt (plus, optionally, the
orchestrator's current plan as its own cached block) and a volatile user
message, get back a JSON object that matches a schema. Every call is gated by
the spend governor and recorded in the ledger. Anything that stops a usable
answer (budget, refusal, truncation, timeout, API error) raises
``LLMUnavailable`` so the caller can play its deterministic fallback; the API
key is never read, logged or stored here (the SDK reads ``ANTHROPIC_API_KEY``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Config
from .ledger import Governor, Ledger


class LLMUnavailable(RuntimeError):
    """No usable model answer: over budget, refused, cut off, timed out or API error."""


@dataclass
class AskRequest:
    game_id: str
    kind: str  # "day_vote", "night_kill", "message", ...
    tier: str  # requested tier: "fast" | "main" | "strong"
    system: list[str]  # stable blocks, cached as one prefix
    user: str  # volatile situation JSON
    schema: dict
    max_tokens: int = 2000  # covers adaptive thinking plus the JSON answer
    effort: str = "low"
    timeout: float = 40.0
    plan: str | None = None  # the orchestrator's current plan, sent after the stable blocks
    max_retries: int = 1  # SDK retries on timeout/5xx; 0 where a clock or a fallback makes a retry worthless


@dataclass
class AskResult:
    data: dict
    tier: str
    model: str
    usd: float
    seconds: float
    extra: dict = field(default_factory=dict)


class LLM(Protocol):
    def ask(self, request: AskRequest) -> AskResult: ...


class ClaudeClient:
    def __init__(self, config: Config, ledger: Ledger, governor: Governor, *, sdk_client: Any = None) -> None:
        self._config = config
        self._ledger = ledger
        self._governor = governor
        self._sdk = sdk_client  # built lazily so importing this module needs no key

    def _client(self) -> Any:
        if self._sdk is None:
            from dotenv import load_dotenv

            load_dotenv()  # no-op if already loaded; never overrides real env vars
            import anthropic

            self._sdk = anthropic.Anthropic(max_retries=1)
        return self._sdk

    def ask(self, request: AskRequest) -> AskResult:
        tier = self._config.force_tier or request.tier
        decision = self._governor.clamp(request.game_id, tier)
        if decision.tier is None:
            raise LLMUnavailable(decision.reason)
        model = self._config.models[decision.tier]
        system = [{"type": "text", "text": text} for text in request.system]
        if system:
            system[-1]["cache_control"] = {"type": "ephemeral"}  # breakpoint after the stable prefix
        if request.plan:
            # Its own breakpoint: the plan is reused by several decisions, and a new plan
            # still reads the stable prefix from the cache.
            system.append({"type": "text", "text": request.plan, "cache_control": {"type": "ephemeral"}})

        started = time.monotonic()
        try:

            response = self._client().with_options(timeout=request.timeout, max_retries=request.max_retries).messages.create(
                model=model,
                max_tokens=request.max_tokens,
                system=system,
                messages=[{"role": "user", "content": request.user}],
                output_config={"effort": request.effort, "format": {"type": "json_schema", "schema": request.schema}},
            )
        except LLMUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - SDK errors: surface only the class, never headers or keys
            raise LLMUnavailable(f"Claude request failed ({type(exc).__name__})") from None
        seconds = time.monotonic() - started

        usage = getattr(response, "usage", None)
        usd = self._ledger.record(
            game_id=request.game_id, kind=request.kind, model=model,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            cache_read=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            cache_write=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
        )
        stop = getattr(response, "stop_reason", None)
        if stop == "refusal":
            raise LLMUnavailable("the model declined this request")
        if stop == "max_tokens":
            raise LLMUnavailable("the answer was cut off at max_tokens")
        text = next((block.text for block in response.content if getattr(block, "type", "") == "text"), "")
        try:
            data = json.loads(text)
        except ValueError:
            raise LLMUnavailable("the model's reply was not valid JSON") from None
        if not isinstance(data, dict):
            raise LLMUnavailable("the model's reply was not a JSON object")
        return AskResult(data=data, tier=decision.tier, model=model, usd=usd, seconds=seconds)
