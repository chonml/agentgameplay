"""Assemble the production agent: config, spend ledger, governor, Claude client."""

from __future__ import annotations

from dotenv import load_dotenv

from .agent import WerewolfAgent
from .config import Config, load_config
from .ledger import Governor, Ledger
from .llm import ClaudeClient
from .telemetry import DecisionLog


def build_agent(config: Config | None = None) -> WerewolfAgent:
    load_dotenv()  # no-op if already loaded; never overrides real env vars
    config = config or load_config()
    llm = None
    if config.llm_enabled:
        ledger = Ledger(config.ledger_path)
        governor = Governor(ledger, cap_usd=config.max_spend_usd, per_game_usd=config.per_game_usd)
        llm = ClaudeClient(config, ledger, governor)
    return WerewolfAgent(llm=llm, config=config, log=DecisionLog(config.log_path))
