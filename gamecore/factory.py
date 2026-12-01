"""Build the model side of one match: the Claude client behind the spend governor, the
orchestrator's planner and the decision log. One ledger file is shared by every game, so
MAX_SPEND_USD caps Werewolf and Pokémon together."""

from __future__ import annotations

from dataclasses import dataclass

from dotenv import load_dotenv

from .config import Config
from .ledger import Governor, Ledger
from .llm import LLM, ClaudeClient
from .plan import Planner
from .telemetry import DecisionLog


@dataclass(frozen=True)
class Brain:
    llm: LLM | None  # None: the model is switched off (WOLF_LLM=0), deterministic play only
    planner: Planner | None  # None: no orchestrator plans (PLANNING=0, or no model)
    log: DecisionLog


def build_brain(config: Config, game_type: str | None) -> Brain:
    load_dotenv()  # no-op if already loaded; never overrides real env vars
    log = DecisionLog(config.log_path)
    if not config.llm_enabled:
        return Brain(llm=None, planner=None, log=log)
    ledger = Ledger(config.ledger_path)
    governor = Governor(ledger, cap_usd=config.max_spend_usd, per_game_usd=config.per_game_cap(game_type))
    llm = ClaudeClient(config, ledger, governor)
    planner = Planner(llm, tier=config.planner_tier, log=log) if config.planning else None
    return Brain(llm=llm, planner=planner, log=log)
