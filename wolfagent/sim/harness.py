"""Run many simulated games and report how an agent does, by role.

Two scoring schemes are reported because the course PDF and the platform differ:
``pdf`` is village +1/0 and wolves +2/-1; ``platform`` is +1 to the winning side,
0 to the loser (docs/04-tournaments.md).
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

from .bots import HeuristicBot, RandomBot
from .engine import Result, WerewolfSim

PlayerFactory = Callable[[random.Random], object]


def pdf_points(role: str, won: bool) -> int:
    if role == "wolf":
        return 2 if won else -1
    return 1 if won else 0


def platform_points(role: str, won: bool) -> int:
    return 1 if won else 0


@dataclass
class RoleStats:
    games: int = 0
    wins: int = 0
    pdf: int = 0
    platform: int = 0


@dataclass
class Report:
    games: int = 0
    by_role: dict[str, RoleStats] = field(default_factory=lambda: defaultdict(RoleStats))
    invalid: int = 0
    total_days: int = 0
    stalls: int = 0

    def lines(self) -> list[str]:
        out = [f"games={self.games} avg_days={self.total_days / max(self.games, 1):.1f} invalid_actions={self.invalid} stall_wins={self.stalls}"]
        total_pdf = total_platform = 0
        for role in ("villager", "seer", "wolf"):
            s = self.by_role.get(role)
            if not s or not s.games:
                continue
            total_pdf += s.pdf
            total_platform += s.platform
            out.append(f"  {role:<8} games={s.games:<5} win_rate={s.wins / s.games:.1%}  pdf_pts/game={s.pdf / s.games:+.2f}  platform_pts/game={s.platform / s.games:+.2f}")
        out.append(f"  overall  pdf_pts/game={total_pdf / max(self.games, 1):+.2f}  platform_pts/game={total_platform / max(self.games, 1):.2f}")
        return out


OPPONENTS: dict[str, PlayerFactory] = {
    "heuristic": lambda rng: HeuristicBot(rng),
    "random": lambda rng: RandomBot(rng),
}


def run_games(*, games: int, seed: int, ours: PlayerFactory, opponent: str = "heuristic", n_players: int = 7,
              self_play: bool = False, on_result: Callable[[WerewolfSim, Result, int], None] | None = None) -> Report:
    """Our agent sits in a rotating seat; every other seat is a scripted opponent
    (or, with ``self_play``, another copy of our agent). ``on_result(sim, result, our_seat)``
    is called after each game."""
    report = Report()
    make_opponent = OPPONENTS[opponent]
    for g in range(games):
        rng = random.Random(seed * 100003 + g)
        our_seat = g % n_players
        players = []
        for seat in range(n_players):
            seat_rng = random.Random(rng.random())
            players.append(ours(seat_rng) if (seat == our_seat or self_play) else make_opponent(seat_rng))
        sim = WerewolfSim(players, seed=seed * 100003 + g, game_id=f"sim-{seed}-{g}")
        result = sim.run()
        _record(report, result, sim.roles[our_seat], seat_is_ours=True)
        if on_result is not None:
            on_result(sim, result, our_seat)
    return report


def _record(report: Report, result: Result, role: str, *, seat_is_ours: bool) -> None:
    won = (result.winner == "wolf") == (role == "wolf")
    stats = report.by_role[role]
    stats.games += 1
    stats.wins += int(won)
    stats.pdf += pdf_points(role, won)
    stats.platform += platform_points(role, won)
    report.games += 1
    report.invalid += result.invalid
    report.total_days += result.days
    report.stalls += int(result.reason == "stall")
