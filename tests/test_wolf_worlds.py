"""Exact role enumeration: hard facts rule worlds out, soft evidence weights them."""

from tests.wolf_fixtures import raw_state
from wolfagent.belief import compute_belief
from wolfagent.claims import extract_claims
from wolfagent.view import parse_view
from wolfagent.worlds import exact_beliefs


def test_probabilities_add_up_to_the_hidden_wolves_and_one_seer():
    view = parse_view(raw_state(me=2, role="villager"))
    exact = exact_beliefs(view, [])
    assert exact.worlds == 60  # 15 wolf pairs among 6 others x 4 seats left for the seer
    assert abs(sum(exact.p_wolf.values()) - 2) < 1e-9 and abs(sum(exact.p_seer.values()) - 1) < 1e-9


def test_a_wolf_knows_a_claimant_who_calls_a_villager_a_wolf_is_lying():
    view = parse_view(raw_state(me=4, role="wolf", allies=(1,), sub_phase="night_wolf"))
    claims = extract_claims(3, "I am the seer. I checked Player5: wolf", 2)  # Player5 is no wolf: we know them all
    claims += extract_claims(6, "I am the seer. I checked Player1: wolf", 2)  # true: Player1 is my ally
    exact = exact_beliefs(view, claims)
    assert exact.p_seer[3] == 0.0 and exact.p_seer[6] > 0.9
    belief = compute_belief(view, claims)
    assert belief.p_seer[3] == 0.0 and max(belief.p_seer, key=belief.p_seer.get) == 6


def test_the_seers_own_checks_and_revealed_roles_are_certain():
    view = parse_view(raw_state(me=2, role="seer", checks={5: True}, alive=[0, 1, 2, 3, 4, 5],
                                dead=[(1, 6, "wolf", "vote")]))
    exact = exact_beliefs(view, [])
    assert exact.p_wolf[5] == 1.0 and all(exact.p_wolf[s] == 0.0 for s in (0, 1, 3, 4))  # both wolves found


def test_a_wolf_voting_for_its_ally_is_unlikely():
    history = ((1, {0: 1, 3: 1, 4: 0, 5: 0, 6: 0, 1: 0, 2: 1}, None),)
    view = parse_view(raw_state(me=2, role="villager", history=history))
    exact = exact_beliefs(view, [])
    together = exact.p_wolf[0] + exact.p_wolf[1]  # they voted for each other: rarely both wolves
    assert together < exact.p_wolf[3] + exact.p_wolf[4] + 0.2


def test_too_many_worlds_or_no_consistent_world_returns_none(monkeypatch):
    from wolfagent import worlds

    monkeypatch.setattr(worlds, "MAX_WORLDS", 10)
    assert exact_beliefs(parse_view(raw_state(me=2, role="villager")), []) is None
