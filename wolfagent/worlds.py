"""Exact role probabilities: enumerate every role assignment this seat cannot rule out.

A "world" gives every living player with an unknown role a role: exactly as many
wolves as are still hidden, and the seer (unless the seer is dead or is me). Hard
facts remove worlds: revealed roles, my own role and checks, a wolf's knowledge of
every wolf, and the rule that a real seer's reported checks are true. Softer
evidence weights the rest, with small, documented likelihood ratios:

- who claims to be the seer: the seer (1.0) far more often than a wolf (0.25) or a
  villager (0.01), and a claimant whose reported checks contradict this world cannot
  be its seer;
- votes: wolves rarely vote for a fellow wolf (0.25), and vote for villagers or
  abstain a little more often than villagers do (1.3);
- night kills: wolves kill the players who accused them (1.5 for each wolf that a
  night-kill victim had accused).

P(wolf) and P(seer) for a player are the weighted share of worlds that give them that
role. A 7-player table has at most 60 worlds and a 16-player table about 15,000, so
this runs in milliseconds; above ``MAX_WORLDS`` (or when every world is ruled out by
contradictory claims) it returns None and the caller keeps its heuristic estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

from .claims import Claim
from .view import WolfView

MAX_WORLDS = 200_000
SEER_CLAIM = {"seer": 1.0, "wolf": 0.25, "villager": 0.01}
WOLF_VOTES_WOLF = 0.25
WOLF_VOTES_VILLAGE = 1.3  # also for abstaining
KILLED_ACCUSER = 1.5


@dataclass(frozen=True)
class Exact:
    p_wolf: dict[int, float]  # every living player but me
    p_seer: dict[int, float]
    worlds: int  # worlds that survived the hard facts


def exact_beliefs(view: WolfView, claims: list[Claim]) -> Exact | None:
    others = list(view.others_alive)
    known: dict[int, str] = {d.seat: d.role for d in view.dead}
    if view.role:
        known[view.me] = view.role
    if view.role == "wolf":
        for seat in others:
            known.setdefault(seat, "wolf" if seat in view.allies else "village")  # village: seer or villager
    for seat, is_wolf in view.checks.items():
        known.setdefault(seat, "wolf" if is_wolf else "village")

    wolves_known = sum(1 for seat, role in known.items() if role == "wolf")
    hidden_wolves = view.wolves_total - wolves_known
    seer_known = any(role == "seer" for role in known.values())
    unknown = [s for s in others if known.get(s) in (None, "village")]
    wolf_pool = [s for s in others if s not in known]  # wolves can only hide among fully unknown seats
    if hidden_wolves < 0 or hidden_wolves > len(wolf_pool):
        return None
    if comb(len(wolf_pool), hidden_wolves) * max(1, len(unknown)) > MAX_WORLDS:
        return None

    claimants = sorted({c.speaker for c in claims if c.kind in ("seer_claim", "check")})
    reports = [c for c in claims if c.kind == "check" and c.target is not None]
    accused_by_victim = {
        (d.seat, c.target) for d in view.dead if d.cause == "night_kill"
        for c in claims if c.speaker == d.seat and c.target is not None and (c.kind == "accuse" or (c.kind == "check" and c.is_wolf))
    }

    total = 0.0
    wolf_weight = {s: 0.0 for s in others}
    seer_weight = {s: 0.0 for s in others}
    count = 0
    for wolves in combinations(wolf_pool, hidden_wolves):
        wolf_set = set(wolves) | {s for s, r in known.items() if r == "wolf"}
        seer_options: list[int | None] = [None] if seer_known else [s for s in unknown if s not in wolf_set] or [None]
        for seer in seer_options:
            weight = _weight(view, wolf_set, seer, known, claimants, reports, accused_by_victim)
            if weight <= 0:
                continue
            count += 1
            total += weight
            for s in others:
                if s in wolf_set:
                    wolf_weight[s] += weight
                elif s == seer:
                    seer_weight[s] += weight
    if total <= 0:
        return None
    return Exact(
        p_wolf={s: w / total for s, w in wolf_weight.items()},
        p_seer={s: w / total for s, w in seer_weight.items()},
        worlds=count,
    )


def _role(seat: int, wolves: set[int], seer: int | None, known: dict[int, str]) -> str:
    if seat in wolves:
        return "wolf"
    if seat == seer:
        return "seer"
    role = known.get(seat)
    return role if role in ("seer", "villager") else "villager"


def _weight(view: WolfView, wolves: set[int], seer: int | None, known: dict[int, str], claimants: list[int],
            reports: list[Claim], accused_by_victim: set[tuple[int, int]]) -> float:
    weight = 1.0
    for claimant in claimants:
        role = _role(claimant, wolves, seer, known)
        if role == "seer":
            for report in reports:
                if report.speaker == claimant and (report.target in wolves) != bool(report.is_wolf):
                    return 0.0  # a real seer's checks are true
        weight *= SEER_CLAIM[role]
    for day in view.history:
        for voter, target in day.votes.items():
            if voter not in wolves:
                continue
            if target is not None and target in wolves:
                weight *= WOLF_VOTES_WOLF
            else:
                weight *= WOLF_VOTES_VILLAGE
    for victim, target in accused_by_victim:
        if target in wolves:
            weight *= KILLED_ACCUSER
    return weight
