"""The per-match router (agent/agent.py) and the generic plan-and-pick agent (gamecore/generic.py)."""

from __future__ import annotations

import json

import pytest

from agent.agent import GameRouter, create_agent
from altruagent import TERMINATE_MESSAGING, DecisionContext
from altruagent.models import GameState
from altruagent.worker import report_game_end
from examples.llm.base import UnsupportedStructuredAction
from gamecore.config import load_config
from gamecore.generic import PLAN_EVERY, GenericAgent
from gamecore.llm import AskResult, LLMUnavailable
from gamecore.plan import Planner
from pokeagent.agent import PokemonAgent
from wolfagent.agent import WerewolfAgent


def ctx(game):
    return DecisionContext(session_id="s", tournament_id=None, game_type=game, agent_id="a", seat_position=0)


def config(tmp_path, games="werewolf,pokemon_vgc_doubles_draft,connect_four", llm="0"):
    return load_config({"ALLOWED_GAMES": games, "WOLF_LLM": llm, "WOLF_LOG_PATH": str(tmp_path / "d.jsonl"),
                        "WOLF_LEDGER_PATH": str(tmp_path / "l.sqlite3")})


def state(actions, **raw):
    return GameState.from_mcp_state({
        "session_id": "s", "status": "in_progress", "phase": "moving", "is_current_actor": True, "is_terminal": False,
        "state_version": 1, "observation": "board", **raw,
        "legal_actions": {"session_id": "s", "state_version": 1, "actions": [
            {"action_id": a, "label": f"Drop in column {a}", "input": {"action_id": a}} for a in actions]},
    })


@pytest.mark.parametrize("game, kind", [("werewolf", WerewolfAgent), ("pokemon_vgc_doubles_draft", PokemonAgent),
                                        ("connect_four", GenericAgent)])
def test_the_router_builds_the_games_own_agent(tmp_path, game, kind):
    router = GameRouter(config(tmp_path))
    router._agent_for(ctx(game))
    assert isinstance(router.agent, kind)


def test_the_router_refuses_games_outside_allowed_games_and_a_second_game(tmp_path):
    router = GameRouter(config(tmp_path, games="connect_four"))
    with pytest.raises(RuntimeError, match="ALLOWED_GAMES"):
        router.choose_action(state(["0", "1"]), ctx("werewolf"))
    router.choose_action(state(["0", "1"]), ctx("connect_four"))
    router.config = config(tmp_path)
    with pytest.raises(RuntimeError, match="this match's agent plays"):
        router.choose_action(state(["0", "1"]), ctx("werewolf"))


def test_messages_go_to_the_games_agent_and_create_agent_is_a_router(tmp_path, monkeypatch):
    router = GameRouter(config(tmp_path))
    assert router.choose_message(state(["0"]), ctx("connect_four")) is TERMINATE_MESSAGING
    monkeypatch.setenv("WOLF_LLM", "0")
    assert isinstance(create_agent(), GameRouter)


class FakeLLM:
    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def ask(self, request):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return AskResult(data=answer, tier=request.tier, model="fake", usd=0.01, seconds=0.1)


PLAN = {"summary": "s", "objective": "Build a vertical four.", "rules": ["Take the centre."]}


def generic(tmp_path, *answers):
    llm = FakeLLM(*answers)
    agent = GenericAgent(llm=llm, config=config(tmp_path, llm="1"), planner=Planner(llm, tier="main", say=lambda _m: None),
                         say=lambda _m: None)
    return agent, llm


def test_the_generic_agent_plans_then_haiku_picks_and_it_replans_on_schedule(tmp_path):
    pick = {"action_id": "3", "reasoning_summary": "Centre."}
    agent, llm = generic(tmp_path, PLAN, *([pick] * PLAN_EVERY), PLAN, pick)
    for _ in range(PLAN_EVERY + 1):
        decision = agent.choose_action(state(["0", "3", "6"]), ctx("connect_four"))
    kinds = [r.kind for r in llm.requests]
    assert kinds == ["plan_generic", *(["action"] * PLAN_EVERY), "plan_generic", "action"]
    assert decision.action.action_id == "3" and llm.requests[1].tier == "fast" and "Take the centre." in llm.requests[1].plan


def test_the_generic_agent_falls_back_and_refuses_templates_and_real_time(tmp_path):
    agent, _ = generic(tmp_path, LLMUnavailable("budget"), LLMUnavailable("budget"))
    assert agent.choose_action(state(["0", "3"]), ctx("connect_four")).action.action_id == "0"
    assert agent.stats["fallback"] == 1
    with pytest.raises(UnsupportedStructuredAction):
        agent.choose_action(state(["0"], pacing={"mode": "realtime"}), ctx("connect_four"))


class Exploding:
    log = None

    def choose_action(self, state, context):
        raise KeyError("observation")

    def choose_message(self, state, context):
        raise ValueError("bad chat")


def test_the_safety_net_plays_a_legal_move_and_logs_the_error(tmp_path):
    router = GameRouter(config(tmp_path), build=lambda game, cfg: Exploding())
    decision = router.choose_action(state(["0", "1"]), ctx("connect_four"))
    assert decision.action_id == "0" and router.errors == 1
    assert router.choose_message(state(["0"]), ctx("connect_four")) is TERMINATE_MESSAGING
    lines = [json.loads(line) for line in (tmp_path / "d.jsonl").read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["error", "error"]
    assert "KeyError" in lines[0]["detail"] and "test_router.py" in lines[0]["trace"]


def test_the_original_error_surfaces_when_no_safe_move_exists(tmp_path):
    router = GameRouter(config(tmp_path), build=lambda game, cfg: Exploding())
    template = state(["submit_team"])  # the smoke agent refuses team building
    with pytest.raises(KeyError):
        router.choose_action(template, ctx("connect_four"))


def test_a_finished_game_writes_one_result_line(tmp_path):
    router = GameRouter(config(tmp_path))
    router.choose_action(state(["0", "1"]), ctx("connect_four"))
    final = GameState.from_mcp_state({"session_id": "s", "status": "completed", "is_terminal": True, "phase": "moving",
                                      "state_version": 9, "observation": ""},
                                     result={"your_return": 1.0, "winner_agent_id": "a", "termination_reason": "completed"})
    router.on_game_end(final, ctx("connect_four"))
    line = json.loads((tmp_path / "d.jsonl").read_text().splitlines()[-1])
    assert line["kind"] == "result" and line["outcome"] == "won" and line["score"] == 1.0
    assert line["stats"]["forced"] == 0 and line["errors"] == 0


def test_the_worker_hands_the_final_state_to_on_game_end_and_survives_its_errors():
    seen, printed = [], []

    class Agent:
        def on_game_end(self, final_state, context):
            seen.append((final_state, context.session_id))
            raise RuntimeError("disk full")

    report_game_end(Agent(), "FINAL", ctx("werewolf"), printed.append)
    report_game_end(object(), "FINAL", ctx("werewolf"), printed.append)  # no hook: nothing happens
    assert seen == [("FINAL", "s")] and printed == ["on_game_end raised RuntimeError('disk full')"]
