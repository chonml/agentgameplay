"""Runtime configuration, read from the environment (or the gitignored .env).

Nothing here is secret: API keys are read by the SDK / starter directly and are
never stored on this object.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

# Model tiers, cheapest to strongest. The ids are the exact strings from the
# Claude API model table (no date suffixes).
TIERS = ("fast", "main", "strong")
DEFAULT_MODELS = {
    "fast": "claude-haiku-5-5",
    "main": "claude-sonnet-5-5",
    "strong": "claude-opus-5-5",
}

DEFAULT_ALLOWED_GAMES = "werewolf"
DEFAULT_MAX_SPEND_USD = 20.0  # soft cap; the Console workspace limit is the hard one
DEFAULT_PER_GAME_USD = 0.40
DEFAULT_LEDGER_PATH = ".spend/ledger.sqlite3"
DEFAULT_LOG_PATH = ".logs/decisions.jsonl"


@dataclass(frozen=True)
class Config:
    allowed_games: frozenset[str]
    max_spend_usd: float
    per_game_usd: float
    ledger_path: Path
    log_path: Path
    models: Mapping[str, str]
    force_tier: str | None  # dev switch: run every LLM decision on one tier
    llm_enabled: bool  # False -> belief-tracker policy only, zero API spend


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def load_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env
    games = frozenset(
        part.strip().lower() for part in (env.get("ALLOWED_GAMES") or DEFAULT_ALLOWED_GAMES).split(",") if part.strip()
    )
    if not games:
        raise ValueError("ALLOWED_GAMES must name at least one game type")
    force = (env.get("WOLF_FORCE_TIER") or "").strip().lower() or None
    if force is not None and force not in TIERS:
        raise ValueError(f"WOLF_FORCE_TIER must be one of {TIERS}, got {force!r}")
    models = {
        tier: (env.get(f"WOLF_{tier.upper()}_MODEL") or DEFAULT_MODELS[tier]).strip() for tier in TIERS
    }
    return Config(
        allowed_games=games,
        max_spend_usd=_float(env, "MAX_SPEND_USD", DEFAULT_MAX_SPEND_USD),
        per_game_usd=_float(env, "WOLF_PER_GAME_USD", DEFAULT_PER_GAME_USD),
        ledger_path=Path(env.get("WOLF_LEDGER_PATH") or DEFAULT_LEDGER_PATH),
        log_path=Path(env.get("WOLF_LOG_PATH") or DEFAULT_LOG_PATH),
        models=models,
        force_tier=force,
        llm_enabled=(env.get("WOLF_LLM") or "1").strip().lower() not in {"0", "false", "off", "no"},
    )
