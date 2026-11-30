"""The simulator's rules, and a regression check that the offline agent beats a random player."""

import random

from altruagent import TERMINATE_MESSAGING, SendMessage
from wolfagent.agent import WerewolfAgent
from wolfagent.config import load_config
from wolfagent.sim.bots import HeuristicBot, RandomBot
from wolfagent.sim.engine import WerewolfSim
from wolfagent.sim.harness import run_games
from wolfagent.telemetry import DecisionLog


class Scripted:
    """Plays ``pick(state)`` -> action_id; speaks only if ``say`` is given."""

    def __init__(self, pick, say=None):
        self.pick, self.say = pick, say

    def choose_action(self, state, context):
        wanted = self.pick(state)
        return next((a for a in state.legal_actions if a.action_id == wanted), wanted)  # an unknown id goes to the engine as-is

    def choose_message(self, state, context):
        return self.say(state) if self.say else TERMINATE_MESSAGING


def first(state):
    return state.legal_actions[0].action_id


def sim_with(roles, pick=first, say=None, **kw):
    sim = WerewolfSim([Scripted(pick, say) for _ in roles], seed=1, **kw)
    sim.roles = list(roles)
    return sim


ROLES = ["wolf", "wolf", "seer", "villager", "villager", "villager", "villager"]


def test_night_one_is_peaceful_and_the_seer_still_checks():
    sim = sim_with(ROLES)
    sim._night(first=True)
    assert sim.dead == [] and sim.alive == set(range(7)) and len(sim.checks[2]) == 1


def test_the_victim_is_the_most_named_and_a_split_goes_to_the_lower_seat():
    wolves = {0: "6", 1: "4"}  # the two wolves disagree
    sim = WerewolfSim([Scripted(lambda s, i=i: wolves.get(i, first(s))) for i in range(7)], seed=1)
    sim.roles = list(ROLES)
    sim._night(first=False)
    assert [d.seat for d in sim.dead] == [4] and sim.dead[0].cause == "night_kill" and sim.dead[0].role == "villager"


def test_everyone_abstaining_three_days_in_a_row_hands_the_game_to_the_wolves():
    sim = sim_with(ROLES, pick=lambda s: next(a.action_id for a in s.legal_actions if a.label == "Abstain") if "vote" in s.legal_actions[0].label.lower() else first(s))
    result = sim.run()
    assert result.winner == "wolf" and result.reason == "stall" and result.days == 3


def test_a_tied_vote_eliminates_nobody():
    # seats 0..6: everyone votes for the next seat, a perfect ring: every seat gets exactly one vote
    sim = sim_with(ROLES, pick=lambda s: str((int(s.raw["your_position"]) + 1) % 7))
    sim.day = 1
    sim._vote()
    assert sim.dead == [] and sim.stall == 1 and sim.history[0]["eliminated"] is None


def test_the_village_wins_by_voting_out_both_wolves():
    def pick(state):
        legal = {a.action_id for a in state.legal_actions}
        if "Kill" in state.legal_actions[0].label or "Investigate" in state.legal_actions[0].label:
            return first(state)
        return next((w for w in ("0", "1") if w in legal), first(state))  # the wolves are seats 0 and 1
    result = sim_with(ROLES, pick=pick).run()
    assert result.winner == "village" and result.invalid == 0


def test_the_wolves_win_at_parity_after_a_night_kill():
    roles = ["wolf", "villager", "villager", "villager", "villager", "villager", "villager"]
    sim = sim_with(roles, n_wolves=1, n_seers=0)
    for seat in (1, 2, 3, 4):  # leave 1 wolf + 1 villager + 1 more: parity after the next kill
        sim.alive.discard(seat)
    assert sim._winner() is None
    sim.alive.discard(5)
    assert sim._winner() == "wolf"  # wolf 1 vs villagers {6}


def test_an_illegal_move_is_counted_and_replaced_by_a_random_legal_one():
    sim = sim_with(ROLES, pick=lambda s: "999")
    sim._night(first=True)
    assert sim.invalid == 1 and len(sim.checks[2]) == 1


def test_an_oversized_message_is_rejected_and_counted():
    sim = sim_with(ROLES, say=lambda s: SendMessage("word " * 51))
    sim._discussion()
    assert sim.invalid == 7 and sim.messages == []


def test_private_messages_are_only_visible_to_their_two_ends():
    state_for = lambda seat: sim._state(seat, "messaging", None, None).raw["new_messages"]
    sim = sim_with(ROLES)
    sim.messages = [{"seq": 0, "sender": 0, "recipients": [1], "content": "psst", "type": "chat"},
                    {"seq": 1, "sender": 2, "recipients": [], "content": "hello", "type": "chat"}]
    assert [m["seq"] for m in state_for(1)] == [0, 1] and [m["seq"] for m in state_for(3)] == [1]


def test_same_seed_same_game():
    def play(seed):
        rng = random.Random(seed)
        return WerewolfSim([HeuristicBot(random.Random(rng.random())) for _ in range(7)], seed=seed).run()
    a, b = play(5), play(5)
    assert (a.winner, a.days, a.roles) == (b.winner, b.days, b.roles)


def ours(_rng):
    return WerewolfAgent(llm=None, config=load_config({}), log=DecisionLog(None), say=lambda _m: None)


def test_the_offline_agent_plays_clean_games_and_beats_random_play():
    mine = run_games(games=350, seed=11, ours=ours)
    baseline = run_games(games=350, seed=11, ours=lambda rng: RandomBot(random.Random(rng.random())))
    assert mine.invalid == 0 and baseline.invalid == 0

    def village(report):
        wins = sum(report.by_role[r].wins for r in ("villager", "seer"))
        games = sum(report.by_role[r].games for r in ("villager", "seer"))
        return wins / games

    assert village(mine) > village(baseline) + 0.10  # measured gap is ~+20 points
    assert mine.by_role["wolf"].wins / mine.by_role["wolf"].games > 0.7


def test_self_play_completes_without_invalid_actions():
    report = run_games(games=40, seed=3, ours=ours, self_play=True)
    assert report.games == 40 and report.invalid == 0
