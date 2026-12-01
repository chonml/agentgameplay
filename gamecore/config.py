"""Runtime configuration, read from the environment (or the gitignored .env).

Nothing here is secret: API keys are read by the SDK / starter directly and are
never stored on this object. The ``WOLF_*`` names predate Pokémon support and
apply to every game; they are kept so existing ``.env`` files keep working.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# Model tiers, cheapest to strongest. The ids are the exact strings from the
# Claude API model table (no date suffixes). "fast" is the executor; the
# orchestrator (planner) runs on "main" or "strong".
TIERS = ("fast", "main", "strong")
PLANNER_TIERS = ("main", "strong")
DEFAULT_MODELS = {
    "fast": "claude-haiku-5-5",
    "main": "claude-sonnet-5-5",
    "strong": "claude-opus-5-5",
}

POKEMON_GAME = "pokemon_vgc_doubles_draft"
DEFAULT_ALLOWED_GAMES = f"werewolf,{POKEMON_GAME}"
DEFAULT_MAX_SPEND_USD = 45.0  # soft cap; the Console workspace limit ($50) is the hard one
DEFAULT_PER_GAME_USD = 0.40
DEFAULT_POKEMON_PER_GAME_USD = 0.60
DEFAULT_PLANNER_TIER = "strong"
DEFAULT_EXECUTOR_TIER = "fast"
DEFAULT_LEDGER_PATH = ".spend/ledger.sqlite3"
DEFAULT_LOG_PATH = ".logs/decisions.jsonl"

_OFF = {"0", "false", "off", "no"}


@dataclass(frozen=True)
class Config:
    allowed_games: frozenset[str]
    max_spend_usd: float
    per_game_usd: float  # Werewolf and any game without its own cap
    pokemon_per_game_usd: float
    ledger_path: Path
    log_path: Path
    models: Mapping[str, str]
    force_tier: str | None  # dev switch: run every LLM decision on one tier
    llm_enabled: bool  # False -> deterministic policies only, zero API spend
    planning: bool  # False -> no orchestrator plans: Werewolf uses its per-decision tier routing
    planner_tier: str  # "main" | "strong": the orchestrator's tier (the governor may lower it)
    executor_tier: str  # "fast" | "main" | "strong": the tier for routine decisions while planning is on

    def per_game_cap(self, game_type: str | None) -> float:
        return self.pokemon_per_game_usd if (game_type or "").startswith("pokemon") else self.per_game_usd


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


def _choice(env: Mapping[str, str], name: str, allowed: tuple[str, ...], default: str | None) -> str | None:
    value = (env.get(name) or "").strip().lower() or default
    if value is not None and value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def load_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env
    games = frozenset(
        part.strip().lower() for part in (env.get("ALLOWED_GAMES") or DEFAULT_ALLOWED_GAMES).split(",") if part.strip()
    )
    if not games:
        raise ValueError("ALLOWED_GAMES must name at least one game type")
    models = {
        tier: (env.get(f"WOLF_{tier.upper()}_MODEL") or DEFAULT_MODELS[tier]).strip() for tier in TIERS
    }
    return Config(
        allowed_games=games,
        max_spend_usd=_float(env, "MAX_SPEND_USD", DEFAULT_MAX_SPEND_USD),
        per_game_usd=_float(env, "WOLF_PER_GAME_USD", DEFAULT_PER_GAME_USD),
        pokemon_per_game_usd=_float(env, "POKEMON_PER_GAME_USD", DEFAULT_POKEMON_PER_GAME_USD),
        ledger_path=Path(env.get("WOLF_LEDGER_PATH") or DEFAULT_LEDGER_PATH),
        log_path=Path(env.get("WOLF_LOG_PATH") or DEFAULT_LOG_PATH),
        models=models,
        force_tier=_choice(env, "WOLF_FORCE_TIER", TIERS, None),
        llm_enabled=(env.get("WOLF_LLM") or "1").strip().lower() not in _OFF,
        planning=(env.get("PLANNING") or "1").strip().lower() not in _OFF,
        planner_tier=_choice(env, "PLANNER_TIER", PLANNER_TIERS, DEFAULT_PLANNER_TIER),
        executor_tier=_choice(env, "EXECUTOR_TIER", TIERS, DEFAULT_EXECUTOR_TIER),
    )
