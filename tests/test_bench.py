"""The benchmark positions, played with the model off: the deterministic fallbacks and the Pokémon
lookahead must get every one right (no network, no key)."""

import pytest

from bench.__main__ import run_one
from bench.positions import ALL
from gamecore.config import load_config
from gamecore.factory import Brain
from gamecore.telemetry import DecisionLog
from wolfagent.claims import extract_claims

CONFIG = load_config({"WOLF_LLM": "0"})
OFF = Brain(llm=None, planner=None, log=DecisionLog(None))


@pytest.mark.parametrize("position", ALL, ids=lambda p: p.id)
def test_every_position_is_solved_without_the_model(position):
    result = run_one(position, CONFIG, OFF, tag="test")
    assert result["score"] == 1.0, result["note"]


@pytest.mark.parametrize("text, expected", [
    ("I am the real seer. Night 1 Player0: villager. Night 2 Player3: wolf.",
     [("seer_claim", None, None), ("check", 0, False), ("check", 3, True)]),
    ("I am the seer. I checked Player6 on night 1: wolf.", [("seer_claim", None, None), ("check", 6, True)]),
    ("N1 P4 = villager, N2 P1 - wolf (I'm the seer)",
     [("seer_claim", None, None), ("check", 4, False), ("check", 1, True)]),
    ("I checked Player3 and Player5 is a villager", [("defend", 5, None)]),  # never a check on Player3
])
def test_claims_in_the_phrasings_llm_players_use(text, expected):
    assert [(c.kind, c.target, c.is_wolf) for c in extract_claims(9, text, 2)] == expected
