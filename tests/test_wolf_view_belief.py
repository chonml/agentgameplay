"""Parsing the server payload, extracting claims, and the belief tracker."""

import pytest

from wolfagent.belief import compute_belief
from wolfagent.claims import extract_claims
from wolfagent.view import parse_view
from tests.wolf_fixtures import raw_state


def test_parse_view_reads_role_private_info_and_the_public_record_by_seat():
    raw = raw_state(me=3, role="seer", checks={0: False, 5: True}, day=3, alive=[0, 2, 3, 5, 6],
                    dead=[(1, 1, "villager", "vote"), (2, 4, "villager", "night_kill")],
                    history=[(1, {0: 1, 2: 1, 3: None, 5: 2}, 1)])
    view = parse_view(raw)
    assert (view.me, view.role, view.day, view.n_players) == (3, "seer", 3, 7)
    assert view.checks == {0: False, 5: True} and view.alive == (0, 2, 3, 5, 6)
    assert [(d.seat, d.role, d.cause) for d in view.dead] == [(1, "villager", "vote"), (4, "villager", "night_kill")]
    assert view.history[0].votes == {0: 1, 2: 1, 3: None, 5: 2} and view.history[0].eliminated == 1
    assert view.role_of_dead(4) == "villager" and view.wolves_total == 2 and view.wolves_alive_est == 2


def test_parse_view_wolf_allies_and_a_bigger_table_default():
    view = parse_view(raw_state(me=4, role="wolf", allies=(1,)))
    assert view.allies == (1,) and view.role == "wolf"
    big = parse_view({**raw_state(), "players": [{"position": i, "name": f"N{i}"} for i in range(12)]})
    assert big.wolves_total == 3


def test_parse_view_survives_garbage():
    view = parse_view({"observation": None, "players": "x", "game_state": []})
    assert view.role is None and view.alive == () and view.history == ()


@pytest.mark.parametrize("text, kinds", [
    ("I am the seer. I checked Player3: wolf.", ["seer_claim", "check"]),
    ("im the seer, investigated player 4 - he is a villager", ["seer_claim", "check"]),
    ("I suspect Player5, vote Player5", ["accuse", "accuse"]),
    ("Player2 is a wolf!", ["accuse"]),
    ("nothing to see here", []),
])
def test_extract_claims_kinds(text, kinds):
    assert [c.kind for c in extract_claims(1, text, 2)] == kinds


def test_extract_claims_check_results():
    claims = extract_claims(1, "As the seer I checked Player3: wolf", 2)
    check = next(c for c in claims if c.kind == "check")
    assert (check.target, check.is_wolf) == (3, True)


def test_belief_prior_matches_the_wolves_left_and_sums_to_them():
    view = parse_view(raw_state(me=2, role="villager"))
    belief = compute_belief(view, [])
    assert set(belief.p_wolf) == {0, 1, 3, 4, 5, 6}
    assert sum(belief.p_wolf.values()) == pytest.approx(2.0, abs=0.05)


def test_voting_for_the_eliminated_innocent_is_more_suspicious_than_abstaining_than_voting_elsewhere():
    history = [(1, {0: 1, 3: 1, 4: 5, 5: 5, 6: None, 2: 1}, 1)]  # Player1, a villager, was eliminated
    view = parse_view(raw_state(me=2, role="villager", day=2, alive=[0, 2, 3, 4, 5, 6],
                                dead=[(1, 1, "villager", "vote")], history=history))
    p = compute_belief(view, []).p_wolf
    assert sum(p.values()) == pytest.approx(2.0, abs=0.05)
    assert p[0] == pytest.approx(p[3]) and p[0] > p[6] > p[4]


def test_a_revealed_wolf_death_lowers_the_wolves_left():
    view = parse_view(raw_state(me=2, role="villager", day=2, alive=[0, 2, 3, 4, 5, 6], dead=[(1, 1, "wolf", "vote")]))
    assert view.wolves_alive_est == 1
    assert sum(compute_belief(view, []).p_wolf.values()) == pytest.approx(1.0, abs=0.05)


def test_the_seer_knows_its_checks_and_treats_another_seer_claim_as_a_wolf():
    view = parse_view(raw_state(me=2, role="seer", checks={5: True, 0: False}))
    claims = extract_claims(3, "I am the seer", 2)
    belief = compute_belief(view, claims)
    assert belief.p_wolf[5] == 1.0 and belief.p_wolf[0] == 0.0
    assert belief.p_wolf[3] == max(v for s, v in belief.p_wolf.items() if s not in (5, 0))  # the counter-claimant leads the rest


def test_a_seer_claim_contradicted_by_a_revealed_role_marks_the_claimant_as_lying():
    view = parse_view(raw_state(me=2, role="villager", day=3, alive=[0, 2, 3, 4, 5, 6],
                                dead=[(1, 1, "villager", "vote")]))
    liar = extract_claims(3, "I am the seer. I checked Player1: wolf", 2)  # Player1 was a villager
    honest = extract_claims(4, "I am the seer. I checked Player5: wolf", 2)
    p = compute_belief(view, liar + honest).p_wolf
    assert p[3] > 0.9 and p[3] > p[4]


def test_two_seer_claimants_are_each_more_suspect_than_a_single_one():
    view = parse_view(raw_state(me=2, role="villager"))
    single = compute_belief(view, extract_claims(3, "I am the seer", 1)).p_wolf[3]
    both = compute_belief(view, extract_claims(3, "I am the seer", 1) + extract_claims(4, "I am the seer", 1)).p_wolf[3]
    assert both > single


def test_a_wolf_sees_allies_as_certain_and_ranks_a_non_ally_seer_claimant_as_the_likely_seer():
    view = parse_view(raw_state(me=4, role="wolf", allies=(1,)))
    belief = compute_belief(view, extract_claims(5, "I am the seer", 1))
    assert belief.p_wolf[1] == 1.0 and belief.p_wolf[0] == 0.0
    assert max(belief.p_seer, key=belief.p_seer.get) == 5 and sum(belief.p_seer.values()) == pytest.approx(1.0, abs=0.05)


def test_a_wolf_with_a_dead_seer_has_no_seer_to_hunt():
    view = parse_view(raw_state(me=4, role="wolf", allies=(1,), alive=[0, 1, 2, 3, 4, 6], dead=[(1, 5, "seer", "night_kill")]))
    assert set(compute_belief(view, []).p_seer.values()) == {0.0}


def test_accusations_today_count_distinct_accusers():
    view = parse_view(raw_state(me=2, role="villager", day=2))
    claims = extract_claims(0, "I suspect Player5", 2) + extract_claims(0, "vote Player5", 2) + extract_claims(1, "suspect Player5", 2)
    assert compute_belief(view, claims).accusations_today == {5: 2}


@pytest.mark.parametrize("text", ["I saw Player1 is a villager", "I found Player3: wolf", "I know Player4 is a villager"])
def test_loose_check_statements_are_read_as_checks(text):
    claims = extract_claims(0, text, 1)
    assert [c.kind for c in claims] == ["check"] and claims[0].target is not None


def test_a_check_statement_makes_the_speaker_a_seer_claimant_even_without_the_word_seer():
    view = parse_view(raw_state(me=2, role="villager", day=1))
    belief = compute_belief(view, extract_claims(0, "I saw Player1 is a villager", 1))
    assert belief.seer_claimants == (0,)
