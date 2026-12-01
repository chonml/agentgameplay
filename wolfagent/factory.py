"""Assemble the production Werewolf agent: config, spend ledger, governor, Claude client, planner."""

from __future__ import annotations

from dotenv import load_dotenv

from gamecore.config import Config, load_config
from gamecore.factory import build_brain

from .agent import GAME_TYPE, WerewolfAgent


def build_agent(config: Config | None = None) -> WerewolfAgent:
    load_dotenv()  # no-op if already loaded; never overrides real env vars
    config = config or load_config()
    brain = build_brain(config, GAME_TYPE)
    return WerewolfAgent(llm=brain.llm, config=config, log=brain.log, planner=brain.planner)
