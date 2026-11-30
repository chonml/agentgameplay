"""Parse one Werewolf ``get_game_state`` payload into a typed, seat-numbered view.

Everything the server sends keys players by display name; this module turns the
names into seat numbers once (via the ``players`` seat map, never by reading a
seat out of a name) so the rest of the agent only handles ints. Parsing is
tolerant: a missing or oddly shaped field degrades to "unknown" and never
raises, because a parse error mid-game would cost a decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

ROLE_RE = re.compile(r"your role:\s*(wolf|werewolf|seer|villager)", re.IGNORECASE)
ALLIES_RE = re.compile(r"your fellow wolves?:\s*([^\n]*)", re.IGNORECASE)
CHECKS_RE = re.compile(r"your investigations?:\s*([^\n]*)", re.IGNORECASE)
CHECK_ITEM_RE = re.compile(r"player\s*(\d+)\s+is\s+(?:a\s+)?(wolf|werewolf|villager)", re.IGNORECASE)
SEAT_RE = re.compile(r"player\s*(\d+)", re.IGNORECASE)
DAY_RE = re.compile(r"day\s+(\d+)\s*\|\s*phase\s+(\w+)", re.IGNORECASE)


@dataclass(frozen=True)
class Death:
    day: int
    seat: int
    role: str  # "wolf" | "seer" | "villager" (revealed truth)
    cause: str  # "vote" | "night_kill" | "resigned"


@dataclass(frozen=True)
class DayVotes:
    day: int
    votes: dict[int, int | None]  # voter seat -> target seat, None = abstain
    eliminated: int | None


@dataclass
class WolfView:
    me: int
    n_players: int
    role: str | None  # "wolf" | "seer" | "villager" | None if unreadable
    allies: tuple[int, ...] = ()
    checks: dict[int, bool] = field(default_factory=dict)  # seat -> is_wolf (my seer results)
    day: int = 1
    sub_phase: str | None = None  # night_wolf | night_seer | day_vote
    alive: tuple[int, ...] = ()
    dead: tuple[Death, ...] = ()
    history: tuple[DayVotes, ...] = ()
    eliminated: bool = False
    winner: str | None = None
    messaging_seconds_left: float | None = None
    terminated: tuple[int, ...] = ()
    names: dict[int, str] = field(default_factory=dict)

    @property
    def others_alive(self) -> tuple[int, ...]:
        return tuple(s for s in self.alive if s != self.me)

    @property
    def wolves_total(self) -> int:
        """Starting wolf count: the default for the table size, or what a wolf is told.
        Organizers may set another number; a non-wolf cannot know, so this is an estimate."""
        default = 2 if self.n_players <= 11 else 3 if self.n_players <= 15 else 4
        told = (1 + len(self.allies)) if self.role == "wolf" else 0
        return max(default, told)

    @property
    def wolves_dead(self) -> int:
        return sum(1 for d in self.dead if d.role == "wolf")

    @property
    def wolves_alive_est(self) -> int:
        return max(0, self.wolves_total - self.wolves_dead)

    def role_of_dead(self, seat: int) -> str | None:
        for d in self.dead:
            if d.seat == seat:
                return d.role
        return None


def _seats(text: str) -> tuple[int, ...]:
    return tuple(int(m) for m in SEAT_RE.findall(text or ""))


def _norm_role(word: str) -> str:
    word = (word or "").lower()
    return "wolf" if word in {"wolf", "werewolf"} else word


def parse_view(raw: dict) -> WolfView:
    observation = str(raw.get("observation") or "")
    me = raw.get("your_position")
    me = me if isinstance(me, int) else -1

    players = [p for p in (raw.get("players") or []) if isinstance(p, dict) and isinstance(p.get("position"), int)]
    by_name = {str(p.get("name")): p["position"] for p in players}
    names = {p["position"]: str(p.get("name")) for p in players}
    n_players = len(players) or 7

    role_match = ROLE_RE.search(observation)
    role = _norm_role(role_match.group(1)) if role_match else None

    allies: tuple[int, ...] = ()
    allies_match = ALLIES_RE.search(observation)
    if allies_match:
        allies = tuple(s for s in _seats(allies_match.group(1)) if s != me)

    checks: dict[int, bool] = {}
    checks_match = CHECKS_RE.search(observation)
    if checks_match:
        for seat, verdict in CHECK_ITEM_RE.findall(checks_match.group(1)):
            checks[int(seat)] = _norm_role(verdict) == "wolf"

    state = raw.get("game_state") if isinstance(raw.get("game_state"), dict) else {}

    day, sub_phase = 1, None
    if isinstance(state.get("day"), int):
        day = state["day"]
    day_match = DAY_RE.search(observation)
    if day_match:
        day = day if isinstance(state.get("day"), int) else int(day_match.group(1))
        sub_phase = day_match.group(2)
    if isinstance(state.get("phase"), str):
        sub_phase = state["phase"]

    alive = tuple(sorted(by_name[n] for n in (state.get("alive") or []) if n in by_name))

    dead: list[Death] = []
    for entry in state.get("dead") or []:
        if not isinstance(entry, dict) or entry.get("player") not in by_name:
            continue
        dead.append(Death(
            day=int(entry.get("day") or 0), seat=by_name[entry["player"]],
            role=_norm_role(str(entry.get("role") or "")), cause=str(entry.get("cause") or ""),
        ))

    history: list[DayVotes] = []
    for entry in state.get("vote_history") or []:
        if not isinstance(entry, dict):
            continue
        votes: dict[int, int | None] = {}
        for voter, target in (entry.get("votes") or {}).items():
            if voter in by_name:
                votes[by_name[voter]] = by_name.get(target) if isinstance(target, str) else None
        eliminated = entry.get("eliminated")
        history.append(DayVotes(
            day=int(entry.get("day") or 0), votes=votes,
            eliminated=by_name.get(eliminated) if isinstance(eliminated, str) else None,
        ))

    seconds = raw.get("messaging_seconds_left")
    return WolfView(
        me=me, n_players=n_players, role=role, allies=allies, checks=checks, day=day, sub_phase=sub_phase,
        alive=alive, dead=tuple(dead), history=tuple(history),
        eliminated=bool(raw.get("eliminated")), winner=state.get("winner") if isinstance(state.get("winner"), str) else None,
        messaging_seconds_left=float(seconds) if isinstance(seconds, (int, float)) else None,
        terminated=tuple(t for t in (raw.get("terminated_messaging") or []) if isinstance(t, int)),
        names=names,
    )
