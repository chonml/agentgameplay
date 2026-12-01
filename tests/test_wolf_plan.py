"""Werewolf with an orchestrator: plan points, executor routing, and plan-following fallbacks (fake model)."""

import pytest

from altruagent import SendMessage
from gamecore.config import load_config
from gamecore.llm import AskResult, LLMUnavailable
from gamecore.plan import Planner
from tests.wolf_fixtures import ctx, raw_state, state, vote_actions
from wolfagent import policy
from wolfagent.agent import WerewolfAgent
from wolfagent.view import parse_view

CONFIG = load_config({})
PLAN = {"summary": "Day 2, nobody claimed.", "objective": "Eliminate Player3.", "rules": ["Vote Player3."],
        "read": "Player3 wolf-leaning.", "vote_target": 3, "vote_unless": "a seer clears Player3",
        "night_target": 5, "say": ["Player3 voted out a villager yesterday; explain that, Player3."]}
VOTE = {"reasoning_summary": "Player3 voted out a villager.", "action_id": "3"}
# Two villagers dead: 5 alive, 2 wolves unrevealed -> one wrong elimination lets the wolves reach parity.
CRITICAL = {"alive": (0, 1, 2, 3, 4), "dead": ((1, 5, "villager", "vote"), (2, 6, "villager", "night_kill"))}


class FakeLLM:
    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def ask(self, request):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return AskResult(data=answer, tier=request.tier, model="fake", usd=0.01, seconds=0.1)


def planned_agent(*answers):
    llm = FakeLLM(*answers)
    planner = Planner(llm, tier="strong", say=lambda _m: None)
    return WerewolfAgent(llm=llm, config=CONFIG, say=lambda _m: None, planner=planner), llm


def test_the_first_daytime_decision_gets_a_plan_and_the_fast_executor_follows_it():
    agent, llm = planned_agent(PLAN, VOTE)
    decision = agent.choose_action(state(me=2, actions=vote_actions(2)), ctx())

    plan_request, vote_request = llm.requests
    assert plan_request.kind == "plan_day" and plan_request.tier == "strong"
    assert plan_request.schema["properties"]["vote_target"] == {"type": ["integer", "null"]}
    assert "STRATEGIST" in plan_request.system[-1] and "Strategy notes" in plan_request.system[-2]
    assert vote_request.tier == "fast" and '"vote_target":3' in vote_request.plan
    assert decision.action.action_id == "3" and agent.stats["plan"] == 1 and agent.stats["llm"] == 1


def test_one_plan_per_day_unless_something_changes():
    agent, llm = planned_agent(PLAN, {"decision": "end", "message": "", "recipient": None}, VOTE)
    agent.choose_message(state(me=2, phase="messaging", seconds=60), ctx())
    agent.choose_action(state(me=2, actions=vote_actions(2)), ctx())
    assert [r.kind for r in llm.requests] == ["plan_day", "message", "day_vote"]


def test_a_new_seer_claim_revises_the_plan_once():
    agent, llm = planned_agent(PLAN, {"decision": "end", "message": "", "recipient": None}, PLAN, VOTE)
    agent.choose_message(state(me=2, phase="messaging", seconds=60), ctx())
    claim = state(me=2, actions=vote_actions(2), messages=[(1, 4, "I am the seer. Player3 is a wolf.")])
    agent.choose_action(claim, ctx())
    assert [r.kind for r in llm.requests] == ["plan_day", "message", "plan_day", "day_vote"]
    assert '"previous_plan"' in llm.requests[2].user


def test_night_decisions_and_forced_moves_never_plan():
    agent, llm = planned_agent({"reasoning_summary": "x", "action_id": "4"})
    agent.choose_action(state(me=2, role="seer", sub_phase="night_seer",
                              actions=[(str(s), f"Investigate Player{s}") for s in (0, 1, 3, 4)]), ctx())
    agent.choose_action(state(me=2, actions=[("3", "Vote to eliminate Player3")]), ctx())
    assert [r.kind for r in llm.requests] == ["night_seer"]


def test_on_a_critical_day_the_orchestrator_votes_itself():
    agent, llm = planned_agent(PLAN, VOTE)
    agent.choose_action(state(me=2, actions=vote_actions(2, alive=CRITICAL["alive"]), **CRITICAL), ctx())
    assert policy.critical_day(parse_view(raw_state(me=2, **CRITICAL)))
    assert llm.requests[1].tier == "strong" and llm.requests[1].plan is not None


def test_the_seer_with_a_living_wolf_found_speaks_through_the_orchestrator():
    view = parse_view(raw_state(me=2, role="seer", checks={4: True}))
    assert policy.plan_route("message", view, "main") == ("main", "low")
    assert policy.plan_route("day_vote", view, "main") == ("fast", "medium")


def test_a_failed_plan_still_lets_the_executor_decide_and_retries_are_bounded():
    agent, llm = planned_agent(LLMUnavailable("budget"), VOTE, LLMUnavailable("budget"), VOTE, VOTE)
    for _ in range(3):
        agent.choose_action(state(me=2, actions=vote_actions(2)), ctx())
    assert [r.kind for r in llm.requests] == ["plan_day", "day_vote", "plan_day", "day_vote", "day_vote"]
    assert llm.requests[1].plan is None and agent.stats["llm"] == 3


def test_when_the_executor_fails_the_fallback_plays_the_plans_target():
    agent, _ = planned_agent(PLAN, LLMUnavailable("timeout"))
    decision = agent.choose_action(state(me=2, actions=vote_actions(2)), ctx())
    assert decision.action.action_id == "3" and agent.stats["fallback"] == 1


def test_a_wolf_is_told_its_plans_kill_target_for_the_whisper_and_says_the_plans_lines():
    wolf_plan = {**PLAN, "night_target": 5}
    agent, llm = planned_agent(wolf_plan, {"decision": "send", "message": "Night target: Player5.", "recipient": 1})
    decision = agent.choose_message(state(me=4, role="wolf", allies=(1,), phase="messaging", seconds=60), ctx(seat=4))
    assert isinstance(decision, SendMessage) and decision.recipients == [1]
    assert "Your plan's target is Player5." in llm.requests[1].user

    agent, llm = planned_agent(PLAN, {"decision": "end", "message": "", "recipient": None})
    agent.choose_message(state(me=2, phase="messaging", seconds=60), ctx())
    assert "send the next one you have not used" in llm.requests[1].user


def test_no_plan_when_the_discussion_is_nearly_over():
    agent, llm = planned_agent({"decision": "end", "message": "", "recipient": None})
    agent.choose_message(state(me=2, phase="messaging", seconds=15), ctx())
    assert [r.kind for r in llm.requests] == ["message"]


class SlowClock:
    """Each model call takes ``step`` seconds of game time."""

    def __init__(self, step):
        self.now, self.step = 0.0, step

    def __call__(self):
        return self.now


def test_a_slow_plan_leaves_the_vote_a_bounded_timeout_and_no_time_means_the_fallback():
    clock = SlowClock(0)
    agent, llm = planned_agent(PLAN, VOTE)
    agent.clock = clock
    original = llm.ask

    def slow(request):
        clock.now += 35.0 if request.kind.startswith("plan") else 1.0
        return original(request)

    llm.ask = slow
    agent.choose_action(state(me=2, actions=vote_actions(2)), ctx())
    vote = llm.requests[1]
    assert vote.timeout == pytest.approx((95.0 - 35.0) / 2) and vote.max_retries == 1

    agent, llm = planned_agent(PLAN)
    agent.clock = clock
    llm.ask = lambda request: (setattr(clock, "now", clock.now + 92.0), FakeLLM.ask(llm, request))[1]
    decision = agent.choose_action(state(me=2, actions=vote_actions(2)), ctx())
    assert decision.action.action_id == "3" and agent.stats["fallback"] == 1  # the plan's target, no vote call


def test_a_message_after_a_plan_fits_what_is_left_of_the_window_with_no_retry():
    clock = SlowClock(0)
    agent, llm = planned_agent(PLAN, {"decision": "end", "message": "", "recipient": None})
    agent.clock = clock
    original = llm.ask
    llm.ask = lambda request: (setattr(clock, "now", clock.now + (20.0 if request.kind.startswith("plan") else 1)),
                               original(request))[1]
    agent.choose_message(state(me=2, phase="messaging", seconds=45), ctx())
    message = llm.requests[1]
    assert message.timeout == pytest.approx(45 - 20 - 4) and message.max_retries == 0


def test_the_executor_tier_is_configurable():
    from wolfagent.agent import WerewolfAgent as Agent

    llm = FakeLLM(PLAN, VOTE)
    agent = Agent(llm=llm, config=load_config({"EXECUTOR_TIER": "main"}), say=lambda _m: None,
                  planner=Planner(llm, tier="strong", say=lambda _m: None))
    agent.choose_action(state(me=2, actions=vote_actions(2)), ctx())
    assert [r.tier for r in llm.requests] == ["strong", "main"]
