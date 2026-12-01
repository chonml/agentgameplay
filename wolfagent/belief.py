"""Deterministic belief tracker: who is probably a wolf (or the seer).

This is the structured evidence the model reasons over; it never decides alone
except in the emergency fallback. Everything is recomputed from the public
record each time, so there is no hidden state to drift. Weights are heuristics
(log-odds nudges), kept small and documented so they can be tuned against the
simulator:

- Pool and prior: unknown seats share the wolves still alive, so the prior is
  (wolves alive and unidentified) / (unknown seats).
- A vote on someone later revealed innocent leans wolf; a vote on a revealed
  wolf leans village; abstaining leans wolf (stalling helps the wolves).
- Seer claims: a second claimant makes each claimant suspect; my own seer role
  makes every other claimant a wolf; a claim whose reported checks contradict
  revealed roles (or what I know about myself) is a liar.
- Reported checks count in proportion to how credible the reporter is.
- Finally the probabilities are shifted so they sum to the number of wolves
  still unidentified, keeping them consistent with the death count.

Then the exact enumeration of role assignments (``worlds.py``) is blended in: the
two estimates are averaged in log-odds, and wherever the enumeration is certain
(a claimant whose checks contradict a revealed role cannot be the seer, and so on)
it wins outright. For wolves it removes provably false seer claimants from P(seer).
On 3,000 offline games per seed against the scripted bots the blend matched or
slightly beat the heuristic alone; its real use is against fake claims, which those
bots never make.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .claims import Claim
from .view import WolfView
from .worlds import exact_beliefs

VOTE_ON_INNOCENT = 0.7
VOTE_ON_WOLF = -1.0
ABSTAIN = 0.3
VOTED_FOR_ME = 0.4
MULTI_CLAIMANT = 0.9
SINGLE_CLAIMANT = 0.1
CAUGHT_LYING = 3.0
CHECK_WOLF = 1.6
CHECK_VILLAGER = -0.9
FALSE_ACCUSATION_OF_ME = 2.5


@dataclass
class Belief:
    p_wolf: dict[int, float] = field(default_factory=dict)  # alive seats other than me
    p_seer: dict[int, float] = field(default_factory=dict)  # wolves only: who might be the seer
    seer_claimants: tuple[int, ...] = ()
    protected_seer: int | None = None  # villagers only: a lone, uncontradicted seer claimant who must not be voted out
    accusations_today: dict[int, int] = field(default_factory=dict)  # target -> distinct accusers
    notes: list[str] = field(default_factory=list)


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _normalize(logits: dict[int, float], target_sum: float) -> dict[int, float]:
    """Shift all logits by one constant so the probabilities sum to ``target_sum``."""
    if not logits:
        return {}
    target_sum = min(max(target_sum, 0.0), float(len(logits)))
    low, high = -30.0, 30.0
    for _ in range(60):
        mid = (low + high) / 2
        if sum(_sigmoid(v + mid) for v in logits.values()) < target_sum:
            low = mid
        else:
            high = mid
    shift = (low + high) / 2
    return {s: min(max(_sigmoid(v + shift), 0.01), 0.99) for s, v in logits.items()}


def compute_belief(view: WolfView, claims: list[Claim]) -> Belief:
    belief = Belief()
    me, others = view.me, list(view.others_alive)
    # A player who states a specific check result is a seer claimant even without the word "seer".
    seer_claimants = sorted({c.speaker for c in claims if c.kind in {"seer_claim", "check"} and c.speaker != me})
    belief.seer_claimants = tuple(seer_claimants)
    belief.accusations_today = _accusations(view, claims)

    exact = exact_beliefs(view, claims)
    if view.role == "wolf":
        belief.p_wolf = {s: (1.0 if s in view.allies else 0.0) for s in others}
        belief.p_seer = _seer_beliefs(view, claims, seer_claimants)
        if exact is not None:  # a claimant whose checks contradict what wolves know is not the seer
            ruled_out = {s for s, p in exact.p_seer.items() if p == 0.0 and belief.p_seer.get(s, 0) > 0}
            if ruled_out and len(ruled_out) < len(belief.p_seer):
                kept = {s: (0.0 if s in ruled_out else p) for s, p in belief.p_seer.items()}
                total = sum(kept.values()) or 1.0
                belief.p_seer = {s: p / total for s, p in kept.items()}
        return belief

    known_wolf = {s for s in others if view.checks.get(s) is True}
    known_inno = {s for s in others if view.checks.get(s) is False}
    pool = [s for s in others if s not in known_wolf and s not in known_inno]
    wolves_unknown = min(max(view.wolves_alive_est - len(known_wolf), 0), len(pool))
    prior = wolves_unknown / len(pool) if pool else 0.0
    logits = {s: _logit(prior) for s in pool}

    for day in view.history:  # evidence from votes
        target_role = view.role_of_dead(day.eliminated) if day.eliminated is not None else None
        for voter, target in day.votes.items():
            if voter not in logits:
                continue
            if target is None:
                logits[voter] += ABSTAIN
            elif target == me:
                logits[voter] += VOTED_FOR_ME
            elif target == day.eliminated and target_role in {"villager", "seer"}:
                logits[voter] += VOTE_ON_INNOCENT
            elif target == day.eliminated and target_role == "wolf":
                logits[voter] += VOTE_ON_WOLF

    # Seer claims, credibility and reported checks (two passes: credibility feeds the checks).
    def liar(claimant: int) -> bool:
        for c in claims:
            if c.speaker != claimant or c.kind != "check" or c.target is None:
                continue
            truth = _truth_about(view, c.target)
            if truth is not None and truth != c.is_wolf:
                return True
        return False

    alive_claimants = [c for c in seer_claimants if c in view.alive]
    for claimant in alive_claimants:
        if claimant not in logits:
            continue
        if view.role == "seer":
            logits[claimant] += CAUGHT_LYING * 2  # I am the seer; another claimant is a wolf
        elif len(seer_claimants) >= 2:
            logits[claimant] += MULTI_CLAIMANT
        else:
            logits[claimant] += SINGLE_CLAIMANT
        if liar(claimant):
            logits[claimant] += CAUGHT_LYING

    first_pass = _normalize(logits, wolves_unknown)

    def credibility(claimant: int) -> float:
        if view.role == "seer":
            return 0.0
        role = view.role_of_dead(claimant)
        if role is not None:
            return {"seer": 0.97, "wolf": 0.0}.get(role, 0.05)
        if liar(claimant):
            return 0.02
        return 1.0 - first_pass.get(claimant, 0.5)

    for c in claims:
        if c.kind != "check" or c.target is None or c.speaker == me:
            continue
        weight = credibility(c.speaker)
        if c.target == me:
            if c.is_wolf and c.speaker in logits:  # they call me a wolf, and I know I am not
                logits[c.speaker] += FALSE_ACCUSATION_OF_ME
            continue
        if c.target in logits:
            logits[c.target] += (CHECK_WOLF if c.is_wolf else CHECK_VILLAGER) * weight

    belief.p_wolf = _normalize(logits, wolves_unknown)
    if exact is not None:  # blend with the exact enumeration (worlds.py); its certainties win outright
        for s, p in exact.p_wolf.items():
            if s not in belief.p_wolf:
                continue
            if p in (0.0, 1.0):
                belief.p_wolf[s] = p
            else:  # average the two estimates in log-odds
                belief.p_wolf[s] = _sigmoid((_logit(p) + _logit(belief.p_wolf[s])) / 2)
    for s in known_wolf:
        belief.p_wolf[s] = 1.0
    for s in known_inno:
        belief.p_wolf[s] = 0.0
    if len(seer_claimants) >= 2:
        belief.notes.append(f"Seers claimed by {seer_claimants}: at most one is real, the others are wolves.")
    elif view.role == "villager" and len(alive_claimants) == 1 and len(seer_claimants) == 1:
        lone = alive_claimants[0]
        calls_me_wolf = any(c.speaker == lone and c.kind == "check" and c.target == me and c.is_wolf for c in claims)
        if not liar(lone) and not calls_me_wolf:
            belief.protected_seer = lone
            belief.notes.append(f"Player {lone} is the only seer claimant and nothing contradicts them: do not vote them out.")
    return belief


def _truth_about(view: WolfView, seat: int) -> bool | None:
    """Whether ``seat`` is a wolf, if I know it for certain; None if I do not."""
    if seat == view.me:
        return view.role == "wolf"
    role = view.role_of_dead(seat)
    if role is not None:
        return role == "wolf"
    return view.checks.get(seat)


def _accusations(view: WolfView, claims: list[Claim]) -> dict[int, int]:
    accusers: dict[int, set[int]] = {}
    for c in claims:
        if c.day == view.day and c.kind == "accuse" and c.target in view.alive and c.speaker != c.target:
            accusers.setdefault(c.target, set()).add(c.speaker)
    return {t: len(s) for t, s in accusers.items()}


def _seer_beliefs(view: WolfView, claims: list[Claim], claimants: list[int]) -> dict[int, float]:
    candidates = [s for s in view.others_alive if s not in view.allies]
    if not candidates or any(d.role == "seer" for d in view.dead):
        return {s: 0.0 for s in candidates}
    logits = {s: 0.0 for s in candidates}
    for s in claimants:
        if s in logits:
            logits[s] += 3.0  # a non-ally who claims seer is very likely the real one
    ally_set = set(view.allies)
    for c in claims:
        if c.kind == "accuse" and c.target in ally_set and c.speaker in logits:
            logits[c.speaker] = min(logits[c.speaker] + 0.5, 4.0)
        if c.kind == "check" and c.is_wolf and c.target in ally_set and c.speaker in logits:
            logits[c.speaker] += 2.0
    for day in view.history:
        for voter, target in day.votes.items():
            if target in ally_set and voter in logits:
                logits[voter] += 0.4
    return _normalize(logits, 1.0)
