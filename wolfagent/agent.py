"""The Werewolf agent the runtime plays each seat with.

The runtime calls ``choose_action`` for night kills, seer checks and day votes
and ``choose_message`` during each discussion window. Each decision builds a
compact situation (public record, private knowledge, tracker beliefs, extracted
claims, untrusted chat), asks Claude for a structured answer restricted to the
legal options, and validates it. If the model is unavailable (budget, refusal,
timeout) or answers illegally, a deterministic belief-based move is played and
logged as a fallback. Trivial forced moves skip the model.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from altruagent import TERMINATE_MESSAGING, DecisionContext, GameState, SendMessage, WithReasoning

from . import policy, prompts
from .belief import Belief, compute_belief
from .claims import Claim, extract_claims
from .config import Config
from .llm import LLM, AskRequest, LLMUnavailable
from .telemetry import DecisionLog
from .view import WolfView, parse_view

MAX_MESSAGES_PER_WINDOW = 2
WOLF_MAX_MESSAGES = 3  # one extra slot so the private night-target whisper costs no public line
MIN_SECONDS_TO_SPEAK = 8.0  # less discussion time left than this: just end our part
DECISION_TIMEOUT = 40.0  # server idles a decision out at 120 s; stay far inside it
CHAT_IN_PROMPT = 30
CLAIMS_IN_PROMPT = 20


@dataclass
class _Window:
    sent: int = 0
    whispered: bool = False
    ended: bool = False
    seen_at_last_turn: int = 0


@dataclass
class _Msg:
    seq: int
    sender: int
    recipients: list[int]
    text: str
    day: int


@dataclass
class WerewolfAgent:
    llm: LLM | None
    config: Config
    log: DecisionLog = field(default_factory=lambda: DecisionLog(None))
    say: Callable[[str], None] = print
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        self._chat: list[_Msg] = []
        self._seen: set[int] = set()
        self._claims: list[Claim] = []
        self._windows: dict[int, _Window] = {}
        self.stats = {"llm": 0, "fallback": 0, "forced": 0, "usd": 0.0}

    # -- moves ----------------------------------------------------------------------

    def choose_action(self, state: GameState, context: DecisionContext):
        self._require_allowed(context)
        view = parse_view(state.raw)
        self._ingest(state, view)
        candidates = policy.candidates_from(state.legal_actions)
        kind = policy.decision_kind(candidates)
        belief = compute_belief(view, self._claims)
        allowed = policy.filter_candidates(kind, view, candidates, belief.protected_seer)
        by_id = {a.action_id: a for a in state.legal_actions}

        chosen: policy.Candidate | None = None
        summary: str | None = None
        source, detail, usd, seconds, tier = "forced", "", 0.0, 0.0, None
        if len(allowed) == 1:
            chosen = allowed[0]
        else:
            hint = policy.ally_target_hint(view, self._private_to_me(view))
            if self.llm is not None and self.config.llm_enabled and kind != policy.UNKNOWN:
                try:
                    data, tier, usd, seconds = self._ask_action(context, view, belief, kind, allowed, hint)
                    chosen = next(c for c in allowed if c.action_id == data["action_id"])
                    summary, source = str(data.get("reasoning_summary") or ""), "llm"
                except LLMUnavailable as exc:
                    detail = str(exc)
                except (KeyError, StopIteration, TypeError):
                    detail = "the model answered outside the legal options"
            else:
                detail = "no model configured"
            if chosen is None:
                chosen, source = policy.fallback_choice(kind, view, belief, allowed, hint), "fallback"
                self.say(f"[wolf] {kind}: FALLBACK to belief policy ({detail})")

        self._count(source, usd)
        reason = policy.public_reason(kind, view, chosen.seat, summary)  # our own public output only
        self.log.write(
            game=context.session_id, seat=view.me, role=view.role, day=view.day, kind=kind, source=source,
            tier=tier, usd=round(usd, 5), seconds=round(seconds, 2), chosen=chosen.action_id, detail=detail,
            reason=reason, alive=list(view.alive), checks={str(s): w for s, w in view.checks.items()} or None,
            **self._facts(view, votes=True),
        )
        return WithReasoning(by_id[chosen.action_id], reason)

    def choose_message(self, state: GameState, context: DecisionContext):
        self._require_allowed(context)
        view = parse_view(state.raw)
        self._ingest(state, view)
        window = self._windows.setdefault(view.day, _Window())
        total_seen = len(self._chat)
        new_since = total_seen - window.seen_at_last_turn
        mentioned = any(
            re.search(rf"player\s*{view.me}\b", m.text, re.IGNORECASE)
            for m in self._chat[window.seen_at_last_turn:] if m.sender != view.me
        )
        window.seen_at_last_turn = total_seen

        end_reason = None
        if window.ended or window.sent >= self._max_messages(view):
            end_reason = "message budget used"
        elif view.messaging_seconds_left is not None and view.messaging_seconds_left < MIN_SECONDS_TO_SPEAK:
            end_reason = "window nearly closed"
        elif window.sent >= 1 and new_since < 2 and not mentioned:
            end_reason = "nothing new to answer"
        if end_reason:
            window.ended = True
            return TERMINATE_MESSAGING

        if self.llm is None or not self.config.llm_enabled:
            return self._scripted_message(context, view, window, "no model configured")
        try:
            data, tier, usd, seconds = self._ask_message(context, view, window)
        except LLMUnavailable as exc:
            self.say(f"[wolf] message: using the scripted line ({exc})")
            return self._scripted_message(context, view, window, str(exc))
        self._count("llm", usd)

        decision = self._build_message(view, data)
        self.log.write(game=context.session_id, seat=view.me, role=view.role, day=view.day, kind="message",
                       source="llm", tier=tier, usd=round(usd, 5), seconds=round(seconds, 2),
                       chosen="send" if decision is not TERMINATE_MESSAGING else "end",
                       text=getattr(decision, "content", None), to=getattr(decision, "recipients", None) or None,
                       **self._facts(view))
        if decision is TERMINATE_MESSAGING:
            window.ended = True
            return TERMINATE_MESSAGING
        window.sent += 1
        window.whispered = window.whispered or bool(decision.recipients)
        return decision

    @staticmethod
    def _facts(view: WolfView, votes: bool = False) -> dict[str, object]:
        """Public game facts for the decision log: who has died (and as what), and the last day's vote.

        These come from the server's own state, so the log can explain a result afterwards without
        the platform replay. Opponent chat is never included.
        """
        facts: dict[str, object] = {
            "dead": [f"{d.seat}:{d.role}:{d.cause}@{d.day}" for d in view.dead] or None,
        }
        if votes and view.history:
            last = view.history[-1]
            facts["last_vote"] = {
                "day": last.day, "eliminated": last.eliminated,
                "votes": {str(v): t for v, t in sorted(last.votes.items())},
            }
        return facts

    def _max_messages(self, view: WolfView) -> int:
        return WOLF_MAX_MESSAGES if view.role == "wolf" else MAX_MESSAGES_PER_WINDOW

    def _scripted_message(self, context, view: WolfView, window: _Window, why: str):
        """The deterministic voice: used with no model, or when the model is unavailable."""
        belief = compute_belief(view, self._claims)
        lines = policy.fallback_messages(view, belief, policy.ally_target_hint(view, self._private_to_me(view)))
        if window.sent >= len(lines):
            window.ended = True
            return TERMINATE_MESSAGING
        text, recipient = lines[window.sent]
        window.sent += 1
        self._count("fallback", 0.0)
        self.log.write(game=context.session_id, seat=view.me, role=view.role, day=view.day, kind="message",
                       source="fallback", detail=why, chosen="send", text=policy.clean_message(text),
                       to=None if recipient is None else [recipient], **self._facts(view))
        return SendMessage(policy.clean_message(text), None if recipient is None else [recipient])

    # -- model calls ------------------------------------------------------------------

    def _ask_action(self, context, view: WolfView, belief: Belief, kind: str, allowed, hint):
        ids = [c.action_id for c in allowed]
        tier, effort = policy.route(kind, view)
        extra = {}
        if view.role == "wolf":
            extra["ally_private_messages"] = [
                {"from": m["sender"], "text": m["text"]} for m in self._private_to_me(view)[-3:]
            ]
            if hint is not None:
                extra["ally_named_target"] = hint
        request = AskRequest(
            game_id=context.session_id, kind=kind, tier=tier, system=prompts.system_blocks(view.role),
            user=self._situation(kind, view, belief, allowed, extra), schema=prompts.action_schema(ids),
            effort=effort, timeout=DECISION_TIMEOUT,
        )
        result = self.llm.ask(request)
        return result.data, result.tier, result.usd, result.seconds

    def _ask_message(self, context, view: WolfView, window: _Window):
        belief = compute_belief(view, self._claims)
        tier, effort = policy.route("message", view)
        legal_to = [{"id": str(s), "label": f"private message to Player{s}"} for s in view.allies if s in view.alive]
        instructions = (
            "Discussion window: send ONE short message, or end your part. "
            f"You have {self._max_messages(view) - window.sent} message(s) left this window."
        )
        if view.role == "wolf" and legal_to and not window.whispered:
            instructions += (
                " Your ally is alive and has not heard tonight's target: send a PRIVATE message now "
                f"(recipient {legal_to[0]['id']}) naming the player to kill tonight, e.g. 'Night target: Player3.'"
            )
        extra = {
            "instructions": instructions,
            "messages_sent_this_window": window.sent,
            "private_recipients_allowed": [int(x["id"]) for x in legal_to],
        }
        left = view.messaging_seconds_left
        timeout = DECISION_TIMEOUT if left is None else max(5.0, min(DECISION_TIMEOUT, left - 4.0))
        request = AskRequest(
            game_id=context.session_id, kind="message", tier=tier, system=prompts.system_blocks(view.role),
            user=self._situation("message", view, belief, [], extra), schema=prompts.message_schema(),
            effort=effort, timeout=timeout,
        )
        result = self.llm.ask(request)
        return result.data, result.tier, result.usd, result.seconds

    def _build_message(self, view: WolfView, data: dict):
        if data.get("decision") != "send":
            return TERMINATE_MESSAGING
        text = policy.clean_message(data.get("message", ""))
        if not text:
            return TERMINATE_MESSAGING
        recipient = data.get("recipient")
        if isinstance(recipient, bool) or not isinstance(recipient, int):
            recipient = None
        if recipient is not None and not (view.role == "wolf" and recipient in view.allies and recipient in view.alive):
            recipient = None  # only wolves may whisper, and only to a living ally
        if view.role == "wolf" and recipient is None and policy.LEAK_RE.search(text):
            return TERMINATE_MESSAGING  # a public line that would give the wolves away
        return SendMessage(text, None if recipient is None else [recipient])

    # -- context building ----------------------------------------------------------------

    def _situation(self, kind: str, view: WolfView, belief: Belief, allowed, extra: dict) -> str:
        you = {"seat": view.me, "role": view.role, "allies": list(view.allies),
               "checks": {str(s): ("wolf" if w else "villager") for s, w in view.checks.items()}}
        table = {
            "players": view.n_players, "day": view.day, "phase": view.sub_phase, "alive": list(view.alive),
            "wolves_left_est": view.wolves_alive_est,
            "dead": [{"day": d.day, "seat": d.seat, "role": d.role, "cause": d.cause} for d in view.dead],
            "vote_history": [
                {"day": v.day, "votes": {str(a): ("abstain" if b is None else str(b)) for a, b in v.votes.items()},
                 "eliminated": v.eliminated}
                for v in view.history
            ],
        }
        belief_json: dict = {"p_wolf": {str(s): round(p, 2) for s, p in sorted(belief.p_wolf.items())}}
        if view.role == "wolf":
            belief_json = {"p_seer": {str(s): round(p, 2) for s, p in sorted(belief.p_seer.items())}}
        belief_json["seer_claimants"] = list(belief.seer_claimants)
        belief_json["accusations_today"] = {str(s): n for s, n in sorted(belief.accusations_today.items())}
        belief_json["notes"] = belief.notes
        claims = [
            {"day": c.day, "by": c.speaker, "kind": c.kind, "target": c.target, "says_wolf": c.is_wolf}
            for c in self._claims[-CLAIMS_IN_PROMPT:]
        ]
        chat = [
            {"day": m.day, "from": m.sender, "to": "all" if not m.recipients else m.recipients, "text": m.text[:300]}
            for m in self._chat[-CHAT_IN_PROMPT:] if not m.recipients or view.me in m.recipients or m.sender == view.me
        ]
        legal = [{"id": c.action_id, "label": c.label} for c in allowed]
        return prompts.situation_json(decision=kind, you=you, table=table, belief=belief_json, claims=claims,
                                      chat=chat, legal=legal, extra=extra)

    def _private_to_me(self, view: WolfView) -> list[dict]:
        return [{"sender": m.sender, "text": m.text} for m in self._chat if view.me in m.recipients]

    def _ingest(self, state: GameState, view: WolfView) -> None:
        for message in state.new_messages:
            if message.index in self._seen or message.type != "chat":
                continue
            self._seen.add(message.index)
            self._chat.append(_Msg(message.index, message.sender, list(message.recipients), message.content, view.day))
            if message.sender != view.me and not message.recipients:  # claims come from public chat only
                self._claims.extend(extract_claims(message.sender, message.content, view.day))

    def _count(self, source: str, usd: float) -> None:
        self.stats[source] = self.stats.get(source, 0) + 1
        self.stats["usd"] += usd

    def _require_allowed(self, context: DecisionContext) -> None:
        game = (context.game_type or "").lower()
        if game not in self.config.allowed_games:
            raise RuntimeError(f"this agent only plays {sorted(self.config.allowed_games)}, got {game!r}")
