"""The executor step: ask for a move, check it against the legal options, retry once.

The model answers through a schema built from the legal options, and ``build``
turns that answer into the move to send, raising ``InvalidChoice`` when it does
not fit a rule the schema cannot express (two slots switching into the same
Pokémon, a target that is not legal for that move). Such an answer is asked
again once, with the reason, while time allows. Anything else that stops a
usable answer surfaces as ``LLMUnavailable`` so the caller plays its fallback.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from examples.llm.base import InvalidChoice

from .llm import LLM, AskRequest, LLMUnavailable

MIN_ATTEMPT_SECONDS = 3.0  # less time left than this: stop asking and let the caller fall back


@dataclass
class Decided:
    move: Any
    answer: dict
    tier: str
    usd: float
    seconds: float
    attempts: int


def decide(
    llm: LLM, request: AskRequest, build: Callable[[dict], Any], *, attempts: int = 2,
    deadline: float | None = None, clock: Callable[[], float] = time.monotonic,
) -> Decided:
    """Return the first valid move, or raise ``LLMUnavailable`` (out of attempts, time or budget).

    ``deadline`` is on ``clock``'s scale; each request's timeout is capped to what is left.
    Every attempt's cost is summed into the result (and recorded by the client's ledger either way).
    """
    usd = seconds = 0.0
    problem = ""
    for attempt in range(1, attempts + 1):
        current = request
        if deadline is not None:
            left = deadline - clock()
            if left < MIN_ATTEMPT_SECONDS:
                raise LLMUnavailable(f"out of time after {attempt - 1} attempt(s){problem}")
            current = replace(current, timeout=min(current.timeout, left))
        if problem:
            current = replace(current, user=f"{current.user}\n\nYour previous answer was invalid{problem}. "
                                            "Answer again using only the given options.")
        result = llm.ask(current)
        usd, seconds = usd + result.usd, seconds + result.seconds
        try:
            move = build(result.data)
        except InvalidChoice as exc:
            problem = f": {exc}"
            continue
        return Decided(move=move, answer=result.data, tier=result.tier, usd=usd, seconds=seconds, attempts=attempt)
    raise LLMUnavailable(f"no valid answer in {attempts} attempt(s){problem}")
