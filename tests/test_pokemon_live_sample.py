"""The parser, calculator and lookahead on a real battle payload (a self-play Testing game, saved by the
agent; protocol log, battle tag and ids removed). Guards against drift between the documented and the
actual GameAPI shapes."""

import json
import time
from pathlib import Path

from altruagent import DecisionContext
from altruagent.models import GameState
from examples.llm import pokemon
from gamecore.config import load_config
from pokeagent.agent import PokemonAgent
from pokeagent.board import Board, SetBook
from pokeagent.search import lookahead

SAMPLE = json.loads((Path(__file__).parent / "fixtures" / "pokemon_live_sample.json").read_text())


def _sets() -> SetBook:
    sets = SetBook()
    sets.learn(SAMPLE["draft_pick"]["observation"], "me")
    sets.learn(SAMPLE["select_lineup"]["observation"], "me")
    return sets


def _board() -> tuple[Board, list[dict]]:
    battle = SAMPLE["doubles_turn"]
    slots = sorted(battle["action_input"]["action"]["slots"], key=lambda s: s.get("slot", 0))
    return Board.parse(battle["observation"], _sets()), slots


def test_only_the_four_brought_pokemon_count_and_opponent_sets_come_from_the_draft():
    board, _ = _board()
    assert len(SAMPLE["doubles_turn"]["observation"]["team"]) == 6  # the server lists the whole roster
    assert {s["species"] for s in board.our_team} == {"tornadus", "ironhands", "landorustherian", "ironvaliant"}
    assert board.remaining() == (4, 4)
    prompt = board.prompt()
    assert {b["species"] for b in prompt["your_bench"]} == {"landorustherian", "ironvaliant"}
    foe = prompt["their_active"][0]
    assert foe["species"] == "sneasler" and foe["moves"] and foe.get("item")  # filled from the public draft set
    assert prompt["your_active"][0]["boosts"] == {"atk": -1}  # Intimidate, as the server reported it


def test_real_moves_get_damage_estimates_and_the_lookahead_runs_fast():
    board, slots = _board()
    spread = board.annotate(0, slots[0]["options"][0], {"type": "move"})
    assert set(spread["spread_hits"]) == {"OPPONENT sneasler", "OPPONENT arcanine"}  # Bleakwind Storm hits both foes
    assert all(hit["dmg"].endswith("%") for hit in spread["spread_hits"].values())
    started = time.perf_counter()
    result = lookahead(board, slots)
    assert result.lines and time.perf_counter() - started < 1.0


def test_the_agent_plays_the_real_turn_without_a_model():
    battle = SAMPLE["doubles_turn"]
    state = GameState.from_mcp_state({
        "session_id": "sample-game", "status": "in_progress", "phase": "moving", "is_current_actor": True,
        "is_terminal": False, "state_version": 0, "observation": battle["observation"],
        "legal_actions": {"session_id": "sample-game", "state_version": 0, "actions": [
            {"action_id": "doubles_turn", "label": "doubles_turn", "input": battle["action_input"]}]},
    })
    agent = PokemonAgent(llm=None, config=load_config({"WOLF_LLM": "0"}), say=lambda _m: None)
    agent._sets = _sets()
    context = DecisionContext("sample-game", None, "pokemon_vgc_doubles_draft", "me", 0)
    decision = agent.choose_action(state, context)
    choice = pokemon.doubles_choice(state.legal_actions[0], state)
    assert choice.build({"slot_0": {"option": 0, "target": 0}, "slot_1": {"option": 0, "target": 1}})  # template is real
    assert decision.action["type"] == "doubles_turn" and agent.stats["fallback"] == 1
