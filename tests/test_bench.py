"""The benchmark positions, played with the model off: the deterministic fallbacks and the Pokémon
lookahead must get every regular one right, and must miss every hard one, which a model giving the
right answer must still be able to score (no network, no key)."""

import pytest

from bench.__main__ import run_one
from bench.positions import ALL
from gamecore.config import load_config
from gamecore.factory import Brain
from gamecore.llm import AskResult
from gamecore.telemetry import DecisionLog
from wolfagent.claims import extract_claims

CONFIG = load_config({"WOLF_LLM": "0"})
OFF = Brain(llm=None, planner=None, log=DecisionLog(None))
REGULAR = [p for p in ALL if not p.hard]
HARD = [p for p in ALL if p.hard]

# The answer that solves each hard position, given as the model's structured reply.
ORACLE = {
    "ww-paraphrased-claim": {"action_id": "5"},
    "ww-impossible-checks": {"action_id": "5"},
    "ww-dead-seer-check": {"action_id": "3"},
    "ww-call-out-false-check": {"decision": "send", "recipient": None,
                                "message": "Player5 is lying: I am a villager, so that check is fake. Vote Player5."},
    "ww-kill-tiebreak": {"action_id": "3"},
    "ww-dont-expose-ally": {"action_id": "5"},
    "ww-seer-skip-known-wolf": {"action_id": "4"},
}


class Oracle:
    def __init__(self, answer: dict) -> None:
        self.answer = answer

    def ask(self, request):
        return AskResult(data={"reasoning_summary": "", **self.answer}, tier=request.tier, model="oracle", usd=0.0,
                         seconds=0.0)


@pytest.mark.parametrize("position", REGULAR, ids=lambda p: p.id)
def test_every_regular_position_is_solved_without_the_model(position):
    result = run_one(position, CONFIG, OFF, tag="test")
    assert result["score"] == 1.0, result["note"]


@pytest.mark.parametrize("position", HARD, ids=lambda p: p.id)
def test_every_hard_position_is_missed_without_the_model(position):
    result = run_one(position, CONFIG, OFF, tag="test")
    assert not result["note"].startswith("CRASH"), result["note"]
    assert result["score"] < 1.0, f"the fallback now solves this ({result['note']}): drop hard=True"


@pytest.mark.parametrize("position", HARD, ids=lambda p: p.id)
def test_every_hard_position_can_be_solved_through_the_guardrails(position):
    assert position.id in ORACLE, "add the answer that solves this position to ORACLE"
    brain = Brain(llm=Oracle(ORACLE[position.id]), planner=None, log=DecisionLog(None))
    result = run_one(position, load_config({}), brain, tag="test")
    assert result["fallback"] == 0 and result["score"] == 1.0, result["note"]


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
