"""The decision-log report: win rates with intervals, decision sources, clocks, spend, timelines."""

import json

import pytest

from gamecore.report import main, summary, timeline, wilson


def test_wilson_interval_is_wide_for_few_games_and_narrow_for_many():
    low, high = wilson(4, 5)
    assert low == pytest.approx(0.376, abs=0.01) and high == pytest.approx(0.964, abs=0.01)
    low, high = wilson(400, 500)
    assert high - low < 0.08
    assert wilson(0, 0) == (0.0, 1.0)


LINES = [
    {"game": "w1", "kind": "plan_day", "source": "plan", "usd": 0.03, "role": "seer"},
    {"game": "w1", "kind": "day_vote", "source": "llm", "usd": 0.001, "seconds": 2.0, "role": "seer", "day": 1},
    {"game": "w1", "kind": "message", "source": "fallback", "usd": 0, "chosen": "send", "text": "hi"},
    {"game": "w1", "kind": "result", "outcome": "won", "role": "seer", "game_type": "werewolf"},
    {"game": "p1", "game_type": "pokemon_vgc_doubles_draft", "kind": "doubles_turn", "source": "llm", "usd": 0.002,
     "seconds": 41.0, "turn": 3, "chosen": {"type": "doubles_turn"}},
    {"game": "p1", "game_type": "pokemon_vgc_doubles_draft", "kind": "error", "detail": "choose_action: KeyError"},
    {"game": "p1", "game_type": "pokemon_vgc_doubles_draft", "kind": "result", "outcome": "lost"},
    {"game": "p2", "game_type": "pokemon_vgc_doubles_draft", "kind": "result", "outcome": "no result"},
]


def test_summary_counts_outcomes_sources_errors_clocks_and_spend():
    text = "\n".join(summary(LINES))
    assert "pokemon_vgc_doubles_draft" in text and "werewolf" in text
    assert "games=1    wins=0" in text and "(no result=1)" in text  # a server failure is not a loss
    assert "safety_net_errors=1 near_clock=1" in text  # a 41 s battle turn is near the 50 s clock
    assert "seer      games=1    wins=1" in text and "fallback=1 (50.0%)" in text
    assert "$0.031/game" in text


def test_timeline_and_cli(tmp_path, capsys):
    rows = timeline(LINES, "w1")
    assert rows[0].startswith("plan_day") and "OUTCOME won" in rows[-1]
    log = tmp_path / "d.jsonl"
    log.write_text("\n".join(json.dumps(line) for line in LINES) + "\nnot json\n")
    assert main(["--log", str(log), "--game", "p1"]) == 0
    assert "doubles_turn" in capsys.readouterr().out
    assert main(["--log", str(tmp_path / "missing.jsonl")]) == 1
