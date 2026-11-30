"""Werewolf rules engine (WEREWOLF.md), driving agents through the same
``choose_action`` / ``choose_message`` interface the live runtime uses.

Rules implemented: night 1 is peaceful (the seer still checks); from night 2 the
wolves each name a victim (most-named dies, ties to the lower seat) and the seer
checks; the victim leaves at dawn with the role revealed; each day has a chat
window (5 chats of at most 50 words each, ends when everyone has terminated)
then a hidden-ballot plurality vote (tie or all-abstain eliminates nobody);
village wins with no wolves, wolves win at parity or after three days in a row
with no vote elimination.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

from altruagent import TERMINATE_MESSAGING, DecisionContext, GameState, LegalAction, WithReasoning

MAX_CHATS = 5
MAX_WORDS = 50
MAX_DISCUSSION_PASSES = 8
STALL_DAYS = 3


class Player(Protocol):
    def choose_action(self, state: GameState, context: DecisionContext): ...


@dataclass
class Result:
    winner: str  # "village" | "wolf"
    days: int
    roles: list[str]
    invalid: int
    reason: str


@dataclass
class _Death:
    day: int
    seat: int
    role: str
    cause: str


@dataclass
class WerewolfSim:
    players: list[Any]
    seed: int = 0
    n_wolves: int | None = None
    n_seers: int = 1
    game_id: str = "sim"
    roles: list[str] = field(init=False)
    invalid: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        n = len(self.players)
        wolves = self.n_wolves if self.n_wolves is not None else (2 if n <= 11 else 3 if n <= 15 else 4)
        self.rng = random.Random(self.seed)
        self.roles = ["wolf"] * wolves + ["seer"] * self.n_seers + ["villager"] * (n - wolves - self.n_seers)
        self.rng.shuffle(self.roles)
        self.n = n
        self.alive = set(range(n))
        self.dead: list[_Death] = []
        self.history: list[dict] = []  # {"day", "votes": {name: name|"abstain"}, "eliminated": name|None}
        self.checks: dict[int, dict[int, bool]] = {s: {} for s in range(n)}
        self.messages: list[dict] = []
        self.window_start = 0
        self.terminated: set[int] = set()
        self.day = 1
        self.version = 0
        self.stall = 0
        self.names = [f"Agent{i}" for i in range(n)]  # display names differ from seat labels on purpose
        self.seat_map = [{"position": i, "name": self.names[i], "agent_id": f"a{i}"} for i in range(n)]

    # -- public ---------------------------------------------------------------------------

    def run(self) -> Result:
        self._night(first=True)
        while True:
            self._discussion()
            self._vote()
            winner = self._winner()
            if winner:
                return self._result(winner)
            self.day += 1
            self._night(first=False)
            winner = self._winner()
            if winner:
                return self._result(winner)

    # -- phases -----------------------------------------------------------------------------

    def _night(self, *, first: bool) -> None:
        victim = None
        if not first:
            picks = []
            for seat in sorted(s for s in self.alive if self.roles[s] == "wolf"):
                options = sorted(s for s in self.alive if self.roles[s] != "wolf")
                picks.append(self._act(seat, "night_wolf", [(str(s), f"Kill Player{s}") for s in options]))
            if picks:
                counts = Counter(picks)
                top = max(counts.values())
                victim = min(s for s, c in counts.items() if c == top)
        for seat in sorted(s for s in self.alive if self.roles[s] == "seer"):
            options = sorted(s for s in self.alive if s != seat)
            target = self._act(seat, "night_seer", [(str(s), f"Investigate Player{s}") for s in options])
            self.checks[seat][target] = self.roles[target] == "wolf"
        if victim is not None:
            self._kill(victim, "night_kill")

    def _discussion(self) -> None:
        self.window_start = len(self.messages)
        self.terminated = set()
        sent = Counter()
        for _ in range(MAX_DISCUSSION_PASSES):
            for seat in sorted(self.alive):
                if seat in self.terminated:
                    continue
                player = self.players[seat]
                chooser = getattr(player, "choose_message", None)
                decision = TERMINATE_MESSAGING if chooser is None else chooser(self._state(seat, "messaging", None, None), self._ctx(seat))
                if decision is TERMINATE_MESSAGING or sent[seat] >= MAX_CHATS:
                    self.terminated.add(seat)
                    continue
                content = str(decision.content)
                recipients = list(decision.recipients or [])
                if not content.strip() or len(content.split()) > MAX_WORDS or len(recipients) > 1 or seat in recipients or any(r not in range(self.n) for r in recipients):
                    self.invalid += 1  # the server would reject it; treat as terminating
                    self.terminated.add(seat)
                    continue
                sent[seat] += 1
                self.messages.append({"seq": len(self.messages), "sender": seat, "recipients": recipients, "content": content, "type": "chat"})
            if self.terminated >= self.alive:
                break

    def _vote(self) -> None:
        votes: dict[int, int | None] = {}
        for seat in sorted(self.alive):
            options = [(str(s), f"Vote to eliminate Player{s}") for s in sorted(self.alive) if s != seat]
            options.append((str(self.n), "Abstain"))
            choice = self._act(seat, "day_vote", options)
            votes[seat] = None if choice == self.n else choice
        counts = Counter(t for t in votes.values() if t is not None)
        eliminated = None
        if counts:
            top = max(counts.values())
            leaders = [s for s, c in counts.items() if c == top]
            eliminated = leaders[0] if len(leaders) == 1 else None
        self.history.append({
            "day": self.day,
            "votes": {self.names[v]: ("abstain" if t is None else self.names[t]) for v, t in votes.items()},
            "eliminated": None if eliminated is None else self.names[eliminated],
        })
        if eliminated is None:
            self.stall += 1
        else:
            self.stall = 0
            self._kill(eliminated, "vote")

    # -- mechanics ----------------------------------------------------------------------------

    def _kill(self, seat: int, cause: str) -> None:
        self.alive.discard(seat)
        self.dead.append(_Death(self.day, seat, self.roles[seat], cause))

    def _winner(self) -> str | None:
        wolves = sum(1 for s in self.alive if self.roles[s] == "wolf")
        others = len(self.alive) - wolves
        if wolves == 0:
            return "village"
        if wolves >= others or self.stall >= STALL_DAYS:
            return "wolf"
        return None

    def _result(self, winner: str) -> Result:
        reason = "stall" if self.stall >= STALL_DAYS and winner == "wolf" else "elimination"
        return Result(winner, self.day, list(self.roles), self.invalid, reason)

    def _act(self, seat: int, sub_phase: str, options: list[tuple[str, str]]) -> int:
        """Ask a player for a move among ``options``; an illegal answer is counted and replaced."""
        self.version += 1
        state = self._state(seat, "moving", sub_phase, options)
        decision = self.players[seat].choose_action(state, self._ctx(seat))
        if isinstance(decision, WithReasoning):
            decision = decision.action
        action_id = decision.action_id if isinstance(decision, LegalAction) else str(decision)
        legal = {aid for aid, _ in options}
        if action_id not in legal:
            self.invalid += 1
            action_id = self.rng.choice(sorted(legal))
        return int(action_id)

    def _ctx(self, seat: int) -> DecisionContext:
        return DecisionContext(session_id=self.game_id, tournament_id=None, game_type="werewolf",
                               agent_id=f"a{seat}", seat_position=seat)

    # -- server-shaped payloads ---------------------------------------------------------------

    def _visible(self, seat: int, message: dict) -> bool:
        return not message["recipients"] or seat in message["recipients"] or message["sender"] == seat

    def _observation(self, seat: int, sub_phase: str | None) -> str:
        role = self.roles[seat]
        lines = ["=== Werewolf ===", f"Your role: {role.upper()}"]
        if role == "wolf":
            allies = [f"Player{s}" for s in range(self.n) if self.roles[s] == "wolf" and s != seat]
            lines.append(f"Your fellow wolves: {', '.join(allies)}" if allies else "You are the last wolf.")
        elif role == "seer":
            seen = self.checks[seat]
            lines.append("Your investigations: " + ", ".join(f"Player{t} is {'wolf' if w else 'villager'}" for t, w in seen.items())
                         if seen else "You have not investigated anyone yet.")
        else:
            lines.append("You do not know anyone else's role.")
        lines.append(f"Day {self.day} | phase {sub_phase or 'day_vote'} | alive {len(self.alive)}/{self.n}")
        lines.append("Living: " + ", ".join(f"Player{s}" for s in sorted(self.alive)))
        if self.dead:
            lines.append("Dead:")
            for d in self.dead:
                how = "eliminated by vote" if d.cause == "vote" else "killed at night"
                lines.append(f"  day {d.day}: Player{d.seat} was {d.role} ({how})")
        return "\n".join(lines)

    def _state(self, seat: int, phase: str, sub_phase: str | None, options: list[tuple[str, str]] | None) -> GameState:
        self.version += 1
        raw: dict[str, Any] = {
            "session_id": self.game_id, "game_type": "werewolf", "runtime_adapter": "openspiel", "status": "in_progress",
            "state_version": self.version, "phase": phase, "observation": self._observation(seat, sub_phase),
            "is_terminal": False, "is_current_actor": options is not None, "your_position": seat,
            "players": self.seat_map, "eliminated": False, "messaging_enabled": True,
            "messaging_seconds_left": 120.0 if phase == "messaging" else None,
            "terminated_messaging": sorted(self.terminated) if phase == "messaging" else [],
            "new_messages": [m for m in self.messages[self.window_start:] if self._visible(seat, m)] if phase == "messaging" else [],
            "game_state": {
                "day": self.day, "phase": sub_phase or "day_vote", "winner": None,
                "alive": [self.names[s] for s in sorted(self.alive)],
                "dead": [{"day": d.day, "player": self.names[d.seat], "role": d.role, "cause": d.cause} for d in self.dead],
                "vote_history": self.history,
            },
        }
        if options is not None:
            raw["legal_actions"] = {"session_id": self.game_id, "state_version": self.version, "actions": [
                {"action_id": aid, "label": label, "input": {"session_id": self.game_id, "action_id": aid, "state_version": self.version}}
                for aid, label in options
            ]}
        return GameState.from_mcp_state(raw)
