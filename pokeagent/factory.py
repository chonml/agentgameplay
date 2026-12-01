"""Assemble the production Pokémon agent: config, spend ledger, governor, Claude client, planner."""

from __future__ import annotations

from dotenv import load_dotenv

from gamecore.config import POKEMON_GAME, Config, load_config
from gamecore.factory import build_brain

from .agent import PokemonAgent


def build_agent(config: Config | None = None) -> PokemonAgent:
    load_dotenv()  # no-op if already loaded; never overrides real env vars
    config = config or load_config()
    brain = build_brain(config, POKEMON_GAME)
    return PokemonAgent(llm=brain.llm, config=config, log=brain.log, planner=brain.planner)
