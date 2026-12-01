"""The Pokémon agent with a fake model: calculator, board reading, draft, Team Preview, battle turns, clocks."""

from __future__ import annotations

import json

import pytest

from altruagent import DecisionContext, WithReasoning
from altruagent.models import GameState
from gamecore.config import load_config
from gamecore.llm import AskResult, LLMUnavailable
from gamecore.plan import Planner
from pokeagent.agent import PokemonAgent, _opponent_picks_before_next
from pokeagent.board import Board, SetBook
from pokeagent.calc import Battler, Move, damage_range, effectiveness, speed, stat_value
from pokeagent.search import lookahead

CONFIG = load_config({})
CTX = DecisionContext(session_id="p1", tournament_id=None, game_type="pokemon_vgc_doubles_draft", agent_id="me",
                      seat_position=0)
BASE = {
    "incineroar": {"hp": 95, "atk": 115, "def": 90, "spa": 80, "spd": 90, "spe": 60},
    "rillaboom": {"hp": 100, "atk": 125, "def": 90, "spa": 60, "spd": 70, "spe": 85},
    "gyarados": {"hp": 95, "atk": 125, "def": 79, "spa": 60, "spd": 100, "spe": 81},
    "fluttermane": {"hp": 55, "atk": 55, "def": 55, "spa": 135, "spd": 135, "spe": 135},
    "amoonguss": {"hp": 114, "atk": 85, "def": 70, "spa": 85, "spd": 80, "spe": 30},
}
TYPES = {"incineroar": ["FIRE", "DARK"], "rillaboom": ["GRASS"], "gyarados": ["WATER", "FLYING"],
         "fluttermane": ["GHOST", "FAIRY"], "amoonguss": ["GRASS", "POISON"]}


class FakeLLM:
    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def ask(self, request):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return AskResult(data=answer, tier=request.tier, model="fake", usd=0.01, seconds=0.1)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make_agent(*answers, planner=True, clock=None):
    llm = FakeLLM(*answers)
    plan = Planner(llm, tier="strong", say=lambda _m: None) if planner else None
    agent = PokemonAgent(llm=llm, config=CONFIG, planner=plan, say=lambda _m: None, clock=clock or Clock())
    return agent, llm


def raw(obs, legal, version=3):
    return GameState.from_mcp_state({
        "session_id": "p1", "status": "in_progress", "phase": obs.get("phase", "moving"), "is_current_actor": True,
        "is_terminal": False, "state_version": version, "observation": obs,
        "legal_actions": {"session_id": "p1", "state_version": version, "actions": legal},
    })


def user(request) -> dict:
    return json.loads(request.user.split("\n\nYour previous answer")[0])


# -- calculator -------------------------------------------------------------------------------


def test_type_chart_and_level_50_stats():
    assert effectiveness("electric", ("water", "flying")) == 4
    assert effectiveness("ground", ("fire", "flying")) == 0
    assert effectiveness("FAIRY", ("DRAGON", "DARK")) == 4
    assert stat_value("spe", 100, ev=252, nature="jolly") == 167  # the familiar max-speed base-100 number
    assert stat_value("hp", 100) == 175


def test_damage_follows_the_formula_and_its_modifiers():
    attacker = Battler.build(species="a", types=["normal"], stats={"atk": 200, "spa": 200, "spe": 100})
    defender = Battler.build(species="d", types=["water"], stats={"hp": 200, "def": 100, "spd": 100})
    plain = damage_range(attacker, defender, Move("tackle", "fire", "special", 100))
    assert plain == (pytest.approx(0.45 * 0.5 * 0.85, abs=1e-3), pytest.approx(0.45 * 0.5, abs=1e-3))  # (22*100*2/50+2)/200, fire on water
    stab = Battler.build(species="a", types=["electric"], stats={"spa": 200})
    assert damage_range(stab, defender, Move("tb", "electric", "special", 100))[1] == pytest.approx(0.45 * 1.5 * 2, abs=1e-3)
    spread = damage_range(attacker, defender, Move("x", "fighting", "special", 100, spread=True))[1]
    assert spread == pytest.approx(0.45 * 0.75, abs=1e-3)
    levitating = Battler.build(species="d", types=["steel"], stats={"hp": 200, "def": 100}, ability="Levitate")
    assert damage_range(attacker, levitating, Move("eq", "ground", "physical", 100)) == (0.0, 0.0)
    burned = Battler.build(species="a", types=["normal"], stats={"atk": 200}, status="brn")
    assert damage_range(burned, defender, Move("x", "fighting", "physical", 100))[1] == pytest.approx(0.45 / 2, abs=0.01)
    assert speed(Battler.build(species="s", types=[], stats={"spe": 100}), tailwind=True) == 200


def test_multi_hit_crits_knock_off_and_booster_energy_are_counted():
    attacker = Battler.build(species="a", types=["fighting"], stats={"atk": 200})
    defender = Battler.build(species="d", types=["normal"], stats={"hp": 200, "def": 100}, item="Sitrus Berry")
    one_hit = damage_range(attacker, defender, Move("aquajet", "water", "physical", 25))[1]
    assert damage_range(attacker, defender, Move("surgingstrikes", "water", "physical", 25))[1] == pytest.approx(one_hit * 4.5, abs=1e-3)
    plain = damage_range(attacker, defender, Move("crunch", "dark", "physical", 65))[1]
    assert damage_range(attacker, defender, Move("knockoff", "dark", "physical", 65))[1] == pytest.approx(plain * 1.5, abs=1e-3)
    flutter = Battler.build(species="f", types=["ghost"], stats={"atk": 80, "spa": 200, "spe": 205},
                            ability="Protosynthesis", item="Booster Energy")
    assert flutter.stat("spa") == 200 and speed(flutter) == 307  # the highest stat (Speed) is raised 1.5x


# -- fixtures ---------------------------------------------------------------------------------


def mon(species, hp=1.0, fainted=False, **extra):
    return {"species": species, "types": TYPES[species], "base_stats": BASE[species], "current_hp_fraction": hp,
            "fainted": fainted, "boosts": {}, "status": None, **extra}


def move(move_id, move_type, power, category, targets):
    return {"type": "move", "move_id": move_id, "base_power": power, "category": category, "move_type": move_type,
            "current_pp": 10, "accuracy": 100, "targets": [t for t, _, _ in targets],
            "target_options": [{"target": t, "side": side, "species": sp} for t, side, sp in targets]}


FOES = [(1, "opponent", "gyarados"), (2, "opponent", "fluttermane")]
SLOT_0 = [
    move("flareblitz", "fire", 120, "physical", [(-2, "ally", "rillaboom"), *FOES]),
    move("fakeout", "normal", 40, "physical", [(-2, "ally", "rillaboom"), *FOES]),
    move("protect", "normal", 0, "status", [(0, "none", None)]),
    {"type": "switch", "species": "amoonguss"},
]
SLOT_1 = [
    move("woodhammer", "grass", 120, "physical", [(-1, "ally", "incineroar"), *FOES]),
    move("highhorsepower", "ground", 95, "physical", [(-1, "ally", "incineroar"), *FOES]),
    {"type": "switch", "species": "amoonguss"},
]


def doubles(slot_0=SLOT_0, slot_1=SLOT_1):
    template = {"type": "doubles_turn", "target_legend": {"1": "opp A"}, "instructions": "Submit one action per slot.",
                "slots": [{"slot": 0, "board_position": -1, "active": {"species": "incineroar"}, "options": slot_0},
                          {"slot": 1, "board_position": -2, "active": {"species": "rillaboom"}, "options": slot_1}]}
    return [{"action_id": "doubles_turn", "label": "doubles_turn", "input": {"action_id": "doubles_turn", "action": template}}]


def battle_obs(turn=3, flutter_hp=0.2, our_faints=0, clock=None):
    team = {"p1: Incineroar": mon("incineroar"), "p1: Rillaboom": mon("rillaboom"),
            "p1: Amoonguss": mon("amoonguss", fainted=our_faints > 0)}
    obs = {"phase": "moving", "is_doubles": True, "turn": turn,
           "active_pokemon": [mon("incineroar"), mon("rillaboom")],
           "opponent_active_pokemon": [mon("gyarados"), mon("fluttermane", hp=flutter_hp)],
           "team": team, "opponent_team": {"p2: Gyarados": mon("gyarados"), "p2: Flutter Mane": mon("fluttermane", hp=flutter_hp)},
           "weather": {}, "fields": {}, "side_conditions": {}, "opponent_side_conditions": {}}
    if clock is not None:
        obs["clock"] = clock
    return obs


# Fake Out the Gyarados while Rillaboom KOs the 20%-HP Flutter Mane: Flare Blitz is too slow (Flutter Mane
# and a Flying attack from Gyarados can KO Incineroar first) and Fake Out cannot touch a Ghost.
LOOKAHEAD_LINE = {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "fakeout", "target": 1},
                  "slot_1": {"type": "move", "move_id": "woodhammer", "target": 2}}
BATTLE_PLAN = {"summary": "Flutter Mane is low.", "objective": "Remove Flutter Mane, then Gyarados.",
               "rules": ["KO Flutter Mane first."], "win_condition": "Rillaboom cleans up.",
               "threats": ["fluttermane"], "preserve": ["rillaboom"],
               "slot_0": {"option": 0, "target": 2}, "slot_1": {"option": 0, "target": 1}}
EXEC_TURN = {"slot_0": {"option": 0, "target": 2}, "slot_1": {"option": 0, "target": 1},
             "reasoning_summary": "Flare Blitz finishes Flutter Mane."}


# -- board ------------------------------------------------------------------------------------


def test_the_board_adds_damage_ko_and_immunity_to_each_target():
    board = Board.parse(battle_obs(), SetBook())
    fake_out = board.annotate(0, SLOT_0[1], {"type": "move", "targets": [{"target": 2, "is": "OPPONENT fluttermane"}]})
    assert fake_out["targets"][0]["dmg"] == "0% (immune)"
    blitz = board.annotate(0, SLOT_0[0], {"type": "move", "targets": [{"target": 1}, {"target": 2}]})
    gyarados, flutter = blitz["targets"]
    assert gyarados["eff"] == "0.5x" and "ko" not in gyarados and flutter["ko"] == "likely"
    horsepower = board.annotate(1, SLOT_1[1], {"type": "move", "targets": [{"target": 1}]})
    assert horsepower["targets"][0]["dmg"] == "0% (immune)"  # Ground into Flying
    prompt = board.prompt()
    assert prompt["their_active"][1]["hp"] == 20 and prompt["your_bench"][0]["species"] == "amoonguss"
    assert prompt["move_order"][0].startswith("fluttermane (foe)")


def test_best_answer_takes_the_ko_and_never_attacks_an_immune_target_or_the_ally():
    board = Board.parse(battle_obs(), SetBook())
    answer = board.best_answer([{"options": SLOT_0}, {"options": SLOT_1}])
    assert answer["slot_0"] == {"option": 0, "target": 2}  # Flare Blitz KOs Flutter Mane
    assert answer["slot_1"]["option"] == 0 and answer["slot_1"]["target"] in (1, 2)  # Wood Hammer, not High Horsepower


def test_the_last_reserve_goes_to_one_slot_and_the_other_passes():
    board = Board.parse(battle_obs(), SetBook())
    options = [{"type": "switch", "species": "amoonguss"}, {"type": "pass"}]
    answer = board.best_answer([{"options": options}, {"options": options}])
    assert answer == {"slot_0": {"option": 0, "target": None}, "slot_1": {"option": 1, "target": None}}


# -- battle -----------------------------------------------------------------------------------


def test_haiku_plays_a_routine_turn_with_the_plan_and_the_damage_table():
    agent, llm = make_agent(EXEC_TURN)
    agent._plan_attempt_turn = 3  # the orchestrator already had its chance this turn
    decision = agent.choose_action(raw(battle_obs(), doubles()), CTX)

    assert isinstance(decision, WithReasoning)
    assert decision.action == {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "flareblitz", "target": 2},
                               "slot_1": {"type": "move", "move_id": "woodhammer", "target": 1}}
    request = llm.requests[0]
    assert request.tier == "fast" and request.kind == "doubles_turn"
    slots = user(request)["slots"]
    flutter = slots[0]["options"][0]["targets"][2]
    assert flutter["is"].startswith("OPPONENT fluttermane") and flutter["ko"] == "likely"
    assert agent.stats["llm"] == 1


def test_a_faint_triggers_a_replan_that_plays_the_turn_on_the_fast_orchestrator():
    agent, llm = make_agent(BATTLE_PLAN, EXEC_TURN)
    agent.choose_action(raw(battle_obs(turn=3), doubles()), CTX)  # no plan yet: plan
    agent.choose_action(raw(battle_obs(turn=4), doubles()), CTX)  # nothing new: Haiku
    assert [(r.kind, r.tier) for r in llm.requests] == [("plan_battle", "main"), ("doubles_turn", "fast")]
    assert "STRATEGIST PLAN" in llm.requests[1].plan and "slot_0" not in llm.requests[1].plan

    llm.answers.append(BATTLE_PLAN)
    agent.choose_action(raw(battle_obs(turn=5, our_faints=1), doubles()), CTX)  # a faint: replan
    assert llm.requests[-1].kind == "plan_battle" and agent.stats["plan"] == 2


def test_a_low_bank_skips_the_orchestrator_and_no_time_plays_the_best_damage_move():
    agent, llm = make_agent(EXEC_TURN)
    agent.choose_action(raw(battle_obs(clock={"decision_seconds_left": 40, "bank_seconds_left": 120}), doubles()), CTX)
    assert [r.kind for r in llm.requests] == ["doubles_turn"]

    agent, llm = make_agent()
    decision = agent.choose_action(raw(battle_obs(clock={"decision_seconds_left": 9, "bank_seconds_left": 300}), doubles()), CTX)
    assert llm.requests == [] and decision.action == LOOKAHEAD_LINE  # the lookahead's best line
    assert agent.stats["fallback"] == 1


def test_an_invalid_answer_is_retried_once_then_the_fallback_plays():
    both_switch = {"slot_0": {"option": 3, "target": None}, "slot_1": {"option": 2, "target": None}, "reasoning_summary": "x"}
    agent, llm = make_agent(both_switch, EXEC_TURN)
    agent._plan_attempt_turn = 3
    decision = agent.choose_action(raw(battle_obs(), doubles()), CTX)
    assert len(llm.requests) == 2 and "previous answer was invalid" in llm.requests[1].user
    assert decision.action["slot_0"]["move_id"] == "flareblitz"

    agent, llm = make_agent(both_switch, both_switch)
    agent._plan_attempt_turn = 3
    assert agent.choose_action(raw(battle_obs(), doubles()), CTX).action == LOOKAHEAD_LINE
    assert agent.stats["fallback"] == 1


def test_a_turn_with_one_option_per_slot_skips_the_model():
    agent, llm = make_agent()
    decision = agent.choose_action(raw(battle_obs(), doubles([{"type": "switch", "species": "amoonguss"}], [{"type": "pass"}])), CTX)
    assert llm.requests == [] and decision.action["slot_0"] == {"type": "switch", "species": "amoonguss"}
    assert agent.stats["forced"] == 1


# -- team preview -------------------------------------------------------------------------------

ROSTER = ["incineroar", "rillaboom", "amoonguss", "fluttermane", "gyarados", "tornadus"]


def lineup():
    template = {"type": "select_lineup", "roster": ROSTER, "bring_count": 4, "lead_count": 2, "instructions": "Choose 4."}
    return [{"action_id": "select_lineup", "label": "select_lineup", "input": {"action_id": "select_lineup", "action": template}}]


PREVIEW_OBS = {"phase": "team_preview", "your_roster": [{"species": s, "types": TYPES.get(s, [])} for s in ROSTER],
               "opponent_roster": [{"species": "gyarados", "types": TYPES["gyarados"]}]}
PREVIEW_PLAN = {"summary": "s", "objective": "o", "rules": ["r"], "bring": ["incineroar", "rillaboom", "amoonguss", "tornadus"],
                "leads": ["incineroar", "tornadus"], "win_condition": "w", "threats": ["gyarados"], "preserve": ["rillaboom"]}


def test_the_orchestrator_picks_the_lineup_and_its_plan_guides_the_battle():
    agent, llm = make_agent(PREVIEW_PLAN, EXEC_TURN)
    decision = agent.choose_action(raw(PREVIEW_OBS, lineup()), CTX)
    assert decision.action == {"type": "select_lineup", "bring": PREVIEW_PLAN["bring"], "leads": PREVIEW_PLAN["leads"]}
    assert llm.requests[0].tier == "strong" and llm.requests[0].kind == "plan_preview"
    assert decision.reasoning_summary == "Lineup chosen for this matchup."
    agent.choose_action(raw(battle_obs(turn=1), doubles()), CTX)  # within REPLAN_EVERY of the preview plan
    assert llm.requests[1].kind == "doubles_turn" and '"win_condition":"w"' in llm.requests[1].plan


def test_a_bad_plan_lineup_falls_to_haiku_and_then_to_the_first_four():
    bad = {**PREVIEW_PLAN, "leads": ["gyarados", "incineroar"]}  # gyarados is not brought
    agent, llm = make_agent(bad, {"bring": ROSTER[:4], "leads": ROSTER[:2], "reasoning_summary": "x"})
    assert agent.choose_action(raw(PREVIEW_OBS, lineup()), CTX).action["bring"] == ROSTER[:4]
    assert [r.kind for r in llm.requests] == ["plan_preview", "select_lineup"]

    agent, _ = make_agent(LLMUnavailable("budget"), LLMUnavailable("budget"))
    assert agent.choose_action(raw(PREVIEW_OBS, lineup()), CTX).action["leads"] == ROSTER[:2]


# -- draft ------------------------------------------------------------------------------------

CARDS = [{"card_id": f"vgc-{s}", "species": s.title(), "item": f"item{i}", "ability": "x", "nature": "Adamant",
          "evs": {"atk": 252, "spe": 252}, "moves": ["Protect"]} for i, s in enumerate(ROSTER)]


def draft_obs(pick=1, available=CARDS):
    return {"phase": "draft", "pick_number": pick, "picks_remaining": 13 - pick, "first_drafter": "me",
            "current_seat": "me", "available_cards": list(available), "rosters": {"me": [], "them": []}}


def draft_actions(cards=CARDS):
    return [{"action_id": f"draft_pick:{c['card_id']}", "label": f"Draft {c['card_id']}",
             "input": {"action_id": f"draft_pick:{c['card_id']}", "action": {"type": "draft_pick", "card_id": c["card_id"]}}}
            for c in cards]


def test_the_first_pick_is_planned_on_the_fast_orchestrator_within_the_draft_clock():
    plan = {"summary": "s", "objective": "o", "rules": [], "archetype": "Tailwind offense",
            "ranking": ["vgc-tornadus", "vgc-incineroar"], "pick_now": "vgc-tornadus"}
    agent, llm = make_agent(plan)
    decision = agent.choose_action(raw(draft_obs(), draft_actions()), CTX)
    assert decision.action.action_id == "draft_pick:vgc-tornadus" and decision.reasoning_summary == "Drafted Tornadus."
    request = llm.requests[0]
    assert request.tier == "main" and request.timeout <= 7.5
    assert request.schema["properties"]["pick_now"]["enum"][0] == "vgc-incineroar"


def test_later_picks_are_haikus_with_the_ranking_and_fall_back_to_it():
    plan = {"summary": "s", "objective": "o", "rules": [], "archetype": "a",
            "ranking": ["vgc-gyarados", "vgc-incineroar"], "pick_now": "vgc-tornadus"}
    agent, llm = make_agent(plan, {"card_id": "vgc-incineroar", "reasoning_summary": "x"}, LLMUnavailable("slow"))
    agent.choose_action(raw(draft_obs(), draft_actions()), CTX)
    rest = [c for c in CARDS if c["card_id"] != "vgc-tornadus"]
    assert agent.choose_action(raw(draft_obs(4, rest), draft_actions(rest)), CTX).action.action_id == "draft_pick:vgc-incineroar"
    assert llm.requests[1].tier == "fast" and '"ranking"' in llm.requests[1].plan and "pick_now" not in llm.requests[1].plan
    left = [c for c in rest if c["card_id"] != "vgc-incineroar"]
    assert agent.choose_action(raw(draft_obs(5, left), draft_actions(left)), CTX).action.action_id == "draft_pick:vgc-gyarados"


def test_snake_order_counts_the_opponents_picks_before_ours():
    assert _opponent_picks_before_next({"pick_number": 1, "first_drafter": "me"}, "me") == 2
    assert _opponent_picks_before_next({"pick_number": 2, "first_drafter": "me"}, "them") == 0
    assert _opponent_picks_before_next({"pick_number": 12, "first_drafter": "me"}, "me") is None


def test_other_games_are_refused():
    agent, _ = make_agent()
    with pytest.raises(RuntimeError, match="only plays"):
        agent.choose_action(raw(battle_obs(), doubles()), DecisionContext("x", None, "werewolf", "me", 0))


def test_fake_out_after_the_first_turn_and_a_second_protect_are_flagged():
    protect = {"slot_0": {"option": 2, "target": 0}, "slot_1": {"option": 0, "target": 1}, "reasoning_summary": "x"}
    agent, llm = make_agent(EXEC_TURN, protect, EXEC_TURN)
    agent._plan_attempt_turn = None
    agent.planner = None
    agent.choose_action(raw(battle_obs(turn=1), doubles()), CTX)
    first = user(llm.requests[0])["slots"][0]["options"]
    assert "note" not in first[1]  # Fake Out works on Incineroar's first turn out
    agent.choose_action(raw(battle_obs(turn=2), doubles()), CTX)
    agent.choose_action(raw(battle_obs(turn=3), doubles()), CTX)
    third = user(llm.requests[2])["slots"][0]["options"]
    assert third[1]["note"].startswith("FAILS") and third[2]["note"].startswith("likely FAILS")


# -- lookahead ----------------------------------------------------------------------------------


def test_the_lookahead_finds_fake_out_plus_the_ko_and_drops_it_when_fake_out_fails():
    board = Board.parse(battle_obs(), SetBook())
    best = lookahead(board, [{"options": SLOT_0}, {"options": SLOT_1}])
    assert best.lines[0].describe == "incineroar fakeout -> gyarados + rillaboom woodhammer -> fluttermane"
    assert best.lines[0].worst > 0 and best.prompt()["best"][0]["choice"] == best.lines[0].answer
    later = lookahead(board, [{"options": SLOT_0}, {"options": SLOT_1}], fails={(0, 1)})
    assert "fakeout" not in later.lines[0].describe and "woodhammer -> fluttermane" in later.lines[0].describe


def test_the_opponent_model_goes_for_the_ko_it_can_get_and_lines_are_ranked_by_value():
    obs = battle_obs(flutter_hp=1.0)
    obs["active_pokemon"][0] = mon("incineroar", hp=0.1)
    board = Board.parse(obs, SetBook())
    protect = move("protect", "normal", 0, "status", [(0, "none", None)])
    result = lookahead(board, [{"options": [SLOT_0[0], protect]}, {"options": SLOT_1[:1]}])
    # Rillaboom (full HP, weak to Flying, slower than Flutter Mane) is the KO they can take: they double it.
    assert result.their_mix[0][0].count("-> rillaboom") == 2
    assert [line.rank for line in result.lines] == sorted((line.rank for line in result.lines), reverse=True)
    both_into_gyarados = next(line for line in result.lines if line.describe.count("-> gyarados") == 2)
    assert both_into_gyarados.expected < 0 < result.lines[0].expected


def test_redirection_and_helping_hand_change_the_outcome():
    board = Board.parse(battle_obs(flutter_hp=1.0), SetBook())
    follow = move("followme", "normal", 0, "status", [(0, "none", None)])
    hand = move("helpinghand", "normal", 0, "status", [(-2, "ally", "rillaboom")])
    result = lookahead(board, [{"options": [follow, hand, SLOT_0[0]]}, {"options": SLOT_1[:1]}])
    labels = [line.describe for line in result.lines]
    assert any("followme" in label for label in labels) and any("helpinghand" in label for label in labels)


def test_the_first_payload_of_each_phase_is_saved_once_for_parser_checks(tmp_path):
    from gamecore.telemetry import DecisionLog

    agent, _ = make_agent(LLMUnavailable("off"), LLMUnavailable("off"), planner=False)
    agent.log = DecisionLog(tmp_path / "decisions.jsonl")
    agent.choose_action(raw(battle_obs(clock={"decision_seconds_left": 9, "bank_seconds_left": 300}), doubles()), CTX)
    agent.choose_action(raw(battle_obs(turn=4, clock={"decision_seconds_left": 9, "bank_seconds_left": 300}), doubles()), CTX)
    (saved,) = list((tmp_path / "samples").iterdir())
    sample = json.loads(saved.read_text())
    assert list(sample) == ["doubles_turn"] and sample["doubles_turn"]["observation"]["turn"] == 3
