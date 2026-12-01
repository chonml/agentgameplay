"""Pure decision helpers: parse legal actions, apply guardrails, pick fallbacks.

The model chooses among what these functions allow; when it is unavailable the
same functions choose deterministically so the agent always plays a legal,
sensible move (and never stalls the table).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .belief import Belief
from .view import WolfView

NIGHT_KILL, NIGHT_SEER, DAY_VOTE, UNKNOWN = "night_kill", "night_seer", "day_vote", "unknown"

# Phrases that would leak a private role in public text.
LEAK_RE = re.compile(
    r"\b(fellow wolf|fellow wolves|my ally|wolf ally|my wolf|we wolves|our wolf|wolf partner|night target|kill tonight|i am a wolf|i'm a wolf|i am the wolf)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Candidate:
    action_id: str
    label: str
    seat: int | None  # None for Abstain


def candidates_from(legal_actions) -> list[Candidate]:
    out: list[Candidate] = []
    for action in legal_actions:
        label = (action.label or "").strip()
        if label.lower().startswith("abstain"):
            out.append(Candidate(str(action.action_id), label, None))
            continue
        match = re.search(r"player\s*(\d+)", label, re.IGNORECASE)
        seat = int(match.group(1)) if match else (int(action.action_id) if str(action.action_id).isdigit() else None)
        out.append(Candidate(str(action.action_id), label, seat))
    return out


def decision_kind(candidates: list[Candidate]) -> str:
    labels = " ".join(c.label.lower() for c in candidates)
    if "kill" in labels:
        return NIGHT_KILL
    if "investigate" in labels:
        return NIGHT_SEER
    if "vote" in labels or "abstain" in labels:
        return DAY_VOTE
    return UNKNOWN


def filter_candidates(
    kind: str, view: WolfView, candidates: list[Candidate], protected_seer: int | None = None
) -> list[Candidate]:
    """Apply guardrails; never returns an empty list for a non-empty input.

    ``protected_seer`` is a lone, uncontradicted seer claimant a villager must not vote out: voting the
    real seer out on day 1 was the commonest way our village games were lost.
    """
    allowed = list(candidates)
    if kind == DAY_VOTE:
        allowed = _keep(allowed, lambda c: c.seat is not None)  # never abstain when anyone can be voted for
        if view.role == "wolf":
            allowed = _keep(allowed, lambda c: c.seat not in view.allies)
        elif protected_seer is not None:
            allowed = _keep(allowed, lambda c: c.seat != protected_seer)
    elif kind == NIGHT_KILL:
        allowed = _keep(allowed, lambda c: c.seat not in view.allies)
    elif kind == NIGHT_SEER:
        allowed = _keep(allowed, lambda c: c.seat not in view.checks)
    return allowed or list(candidates)


def _keep(items: list[Candidate], predicate) -> list[Candidate]:
    kept = [c for c in items if predicate(c)]
    return kept or items


def ally_target_hint(view: WolfView, private_messages: list[dict]) -> int | None:
    """The kill target an ally named in a private message to me, if any (latest wins)."""
    hint = None
    for msg in private_messages:
        if msg.get("sender") in view.allies:
            seats = [int(s) for s in re.findall(r"player\s*(\d+)", msg.get("text", ""), re.IGNORECASE)]
            if seats:
                hint = seats[-1]
    return hint


def fallback_choice(kind: str, view: WolfView, belief: Belief, candidates: list[Candidate], hint: int | None) -> Candidate:
    """Deterministic move used when the model is unavailable or answers illegally."""
    seated = [c for c in candidates if c.seat is not None] or candidates

    def lowest_seat(items: list[Candidate]) -> Candidate:
        return sorted(items, key=lambda c: (c.seat if c.seat is not None else 99))[0]

    if kind == NIGHT_KILL:
        if hint is not None:
            for c in seated:
                if c.seat == hint:
                    return c
        return max(seated, key=lambda c: (belief.p_seer.get(c.seat, 0.0), -(c.seat or 0)))
    if kind == NIGHT_SEER:
        return max(seated, key=lambda c: (belief.p_wolf.get(c.seat, 0.0), -(c.seat or 0)))
    if kind == DAY_VOTE:
        if view.role == "wolf":  # bandwagon on the table's likely target, else on the likely seer
            return max(seated, key=lambda c: (belief.accusations_today.get(c.seat, 0), belief.p_seer.get(c.seat, 0.0), -(c.seat or 0)))
        return max(seated, key=lambda c: (belief.p_wolf.get(c.seat, 0.0), -(c.seat or 0)))
    return lowest_seat(seated)


def route(kind: str, view: WolfView) -> tuple[str, str]:
    """(tier, effort) for a decision: strongest model only where one call can swing the game."""
    alive = len(view.alive)
    if kind == NIGHT_SEER:
        return "fast", "low"
    if kind == NIGHT_KILL:
        return "main", "low"
    if kind == DAY_VOTE:
        return ("strong" if alive <= 5 else "main"), "medium"
    # messages
    seer_news = view.role == "seer" and any(view.checks.values())
    return ("strong" if alive <= 5 or seer_news else "main"), "low"


def critical_day(view: WolfView) -> bool:
    """One wrong elimination today lets the wolves reach parity by the next morning."""
    wolves = view.wolves_alive_est
    return wolves > 0 and 2 * wolves >= len(view.alive) - 2


def plan_route(kind: str, view: WolfView, orchestrator_tier: str, executor_tier: str = "fast") -> tuple[str, str]:
    """(tier, effort) while an orchestrator plans: the fast executor makes the decision, except
    the ones that can lose the game outright (the vote and the talk on a critical day, and the
    seer revealing a living wolf), which the orchestrator makes itself."""
    seer_news = view.role == "seer" and any(is_wolf and seat in view.alive for seat, is_wolf in view.checks.items())
    if kind == DAY_VOTE and critical_day(view):
        return orchestrator_tier, "medium"
    if kind == "message" and (critical_day(view) or seer_news):
        return orchestrator_tier, "low"
    return executor_tier, ("low" if kind == "message" else "medium")


def public_reason(kind: str, view: WolfView, seat: int | None, model_summary: str | None) -> str | None:
    """The spectator-visible reason sent with a move. Wolves and the seer get a
    code-written line (a model summary could leak a role); villagers may use theirs."""
    if kind != DAY_VOTE or seat is None:
        return None
    template = f"Voting Player{seat}: the votes and claims so far point at them."
    if view.role != "villager" or not model_summary:
        return template
    text = " ".join(model_summary.split())[:200]
    return template if LEAK_RE.search(text) else text


def clean_message(text: str, *, max_words: int = 40, max_chars: int = 280) -> str:
    """Whitespace-normalise and cap length, cutting at a sentence end when one is available."""
    words = " ".join(str(text or "").split()).split(" ")
    cut = " ".join(words[:max_words])[:max_chars].strip()
    if len(words) <= max_words and len(cut) == len(" ".join(words)):
        return cut
    end = max(cut.rfind(mark) for mark in ".!?")
    return cut[: end + 1] if end >= 30 else cut


def fallback_messages(view: WolfView, belief: Belief, hint: int | None = None,
                      named_me: int = 0) -> list[tuple[str, int | None]]:
    """Scripted things to say when the model is unavailable: (text, private recipient or None).

    The seer shares what it found, villagers name their top suspect, wolves whisper a night
    target to a living ally and publicly back the table's likely target. Short, concrete, and
    free of role leaks, so it is safe to use as the emergency voice.
    """
    others = [s for s in view.others_alive]
    out: list[tuple[str, int | None]] = []
    if view.role == "wolf":
        targets = [s for s in others if s not in view.allies]
        living_allies = [a for a in view.allies if a in view.alive]
        if targets and living_allies:
            night = max(targets, key=lambda s: (belief.p_seer.get(s, 0.0), -s))
            out.append((f"Night target: Player{night}.", living_allies[0]))
        if targets:
            public = max(targets, key=lambda s: (belief.accusations_today.get(s, 0), belief.p_seer.get(s, 0.0), -s))
            out.append((f"I suspect Player{public}; their story does not add up.", None))
        return out
    wolves = [s for s, is_wolf in view.checks.items() if is_wolf and s in view.alive]
    if view.role == "seer" and wolves:
        out.append((f"I am the seer. I checked Player{wolves[0]}: wolf. Vote Player{wolves[0]}.", None))
        return out
    pressure = max(belief.accusations_today.get(view.me, 0), named_me)  # named_me: players naming me today
    if view.role == "seer" and pressure >= 2 and not belief.seer_claimants:
        found = ", ".join(f"Player{s}: {'wolf' if w else 'villager'}" for s, w in sorted(view.checks.items()))
        out.append((f"I am the seer. My checks: {found or 'none yet'}. Voting me out helps the wolves.", None))
        return out
    if view.role == "seer" and belief.seer_claimants:
        found = ", ".join(f"Player{s}: {'wolf' if w else 'villager'}" for s, w in sorted(view.checks.items()))
        out.append((f"I am the seer, the other claim is false. My checks: {found or 'none yet'}.", None))
        return out
    suspects = [s for s in others if belief.p_wolf.get(s, 0.0) < 1.0] or others
    if suspects:
        top = max(suspects, key=lambda s: (belief.p_wolf.get(s, 0.0), -s))
        out.append((f"I suspect Player{top}; let us vote on the record, not on silence.", None))
    return out
