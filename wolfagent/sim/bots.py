"""Scripted baseline opponents for the simulator.

They share the agents' interface (``choose_action`` / ``choose_message``) but use
simple, independent heuristics (they do NOT use the belief tracker), so a win
against them is a real signal that the tracker adds something. They are far
weaker than LLM opponents; treat results as a regression harness.
"""

from __future__ import annotations

import random
import re

from altruagent import TERMINATE_MESSAGING, DecisionContext, GameState, SendMessage

from ..view import parse_view


def _seat(label: str) -> int | None:
    match = re.search(r"player\s*(\d+)", label or "", re.IGNORECASE)
    return int(match.group(1)) if match else None


class RandomBot:
    """Picks a uniformly random legal action (abstaining included); never talks."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def choose_action(self, state: GameState, context: DecisionContext):
        return self.rng.choice(state.legal_actions)


class HeuristicBot:
    """A plain player: votes with the loudest accusation, the seer reports a wolf, wolves bandwagon."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.accused: dict[int, int] = {}  # target -> accusations heard today
        self.day = 0
        self.claimed_seer = False
        self.spoke_day = -1

    def _roll_day(self, day: int) -> None:
        if day != self.day:
            self.day, self.accused, self.spoke_day = day, {}, -1

    def _hear(self, state: GameState, view) -> None:
        for m in state.new_messages:
            if m.sender == view.me:
                continue
            for target in re.findall(r"player\s*(\d+)", m.content, re.IGNORECASE):
                self.accused[int(target)] = self.accused.get(int(target), 0) + 1

    def choose_action(self, state: GameState, context: DecisionContext):
        view = parse_view(state.raw)
        self._roll_day(view.day)
        actions = [a for a in state.legal_actions if _seat(a.label) is not None]
        if not actions:
            return state.legal_actions[0]
        if view.role == "wolf":
            actions = [a for a in actions if _seat(a.label) not in view.allies] or actions
        labels = " ".join(a.label.lower() for a in state.legal_actions)
        if "investigate" in labels:
            unchecked = [a for a in actions if _seat(a.label) not in view.checks] or actions
            return self.rng.choice(unchecked)
        if "kill" in labels:
            return self.rng.choice(actions)
        if view.role == "seer" and any(view.checks.values()):  # vote for a wolf I found
            wolves = [a for a in actions if view.checks.get(_seat(a.label)) is True]
            if wolves:
                return wolves[0]
        accused = [(self.accused.get(_seat(a.label), 0), a) for a in actions]
        top = max(n for n, _ in accused)
        if top > 0:
            return self.rng.choice([a for n, a in accused if n == top])
        return self.rng.choice(actions)

    def choose_message(self, state: GameState, context: DecisionContext):
        view = parse_view(state.raw)
        self._roll_day(view.day)
        self._hear(state, view)
        if self.spoke_day == view.day:
            return TERMINATE_MESSAGING
        self.spoke_day = view.day
        if view.role == "seer" and any(view.checks.values()):
            wolf = next(s for s, is_wolf in view.checks.items() if is_wolf)
            return SendMessage(f"I am the seer. I checked Player{wolf}: wolf. Vote Player{wolf}.")
        targets = [s for s in view.others_alive if s not in view.allies]
        if not targets:
            return TERMINATE_MESSAGING
        return SendMessage(f"I suspect Player{self.rng.choice(targets)}.")
