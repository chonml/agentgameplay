"""The Werewolf agent the runtime plays each seat with.

The runtime calls ``choose_action`` for night kills, seer checks and day votes
and ``choose_message`` during each discussion window. Each decision builds a
compact situation (public record, private knowledge, tracker beliefs, extracted
claims, untrusted chat), asks Claude for a structured answer restricted to the
legal options, and validates it. If the model is unavailable (budget, refusal,
timeout) or answers illegally, a deterministic belief-based move is played and
logged as a fallback. Trivial forced moves skip the model.

With a ``planner`` (the production setup), the orchestrator writes a plan at the
first daytime decision of each day, and again (at most once more that day) when
a new seer claim appears or this seat comes under pressure. The fast executor
then makes the routine decisions with that plan in its prompt, and the
orchestrator makes the ones that can lose the game outright itself
(``policy.plan_route``). Without a planner, each decision is routed to a tier on
its own (``policy.route``), as before.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from altruagent import (
    TERMINATE_MESSAGING,
    DecisionContext,
    GameState,
    SendMessage,
    WithReasoning,
)
from gamecore.config import Config
from gamecore.llm import LLM, AskRequest, LLMUnavailable
from gamecore.plan import Plan, Planner
from gamecore.telemetry import DecisionLog

from . import policy, prompts
from .belief import Belief, compute_belief
from .claims import Claim, extract_claims
from .view import WolfView, parse_view

GAME_TYPE = "werewolf"
MAX_MESSAGES_PER_WINDOW = 2
WOLF_MAX_MESSAGES = 3  # one extra slot so the private night-target whisper costs no public line
MIN_SECONDS_TO_SPEAK = 8.0  # less discussion time left than this: just end our part
DECISION_TIMEOUT = 40.0  # one model request
DECISION_BUDGET = 95.0  # a whole move, plan included: the server idles a decision out at 120 s
MIN_SECONDS_FOR_MODEL = 6.0  # less left than this: play the fallback now
CHAT_IN_PROMPT = 30
CLAIMS_IN_PROMPT = 20
MAX_PLANS_PER_DAY = 2  # the day's plan plus one revision (new seer claim, or this seat under pressure)
PLAN_TIMEOUT = 35.0
MIN_SECONDS_TO_PLAN = 20.0  # less discussion time left than this: keep the plan we have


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
    planner: Planner | None = None

    def __post_init__(self) -> None:
        self._chat: list[_Msg] = []
        self._seen: set[int] = set()
        self._claims: list[Claim] = []
        self._windows: dict[int, _Window] = {}
        self._plan: Plan | None = None
        self._plans_by_day: dict[int, int] = {}  # plan attempts per day, failed ones included
        self.stats = {"llm": 0, "fallback": 0, "forced": 0, "plan": 0, "usd": 0.0}
        self.role: str | None = None  # this seat's role, once the server has told us

    # -- moves ----------------------------------------------------------------------

    def choose_action(self, state: GameState, context: DecisionContext):
        started = self.clock()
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
                self._maybe_plan(context, view, belief)
                try:
                    data, tier, usd, seconds = self._ask_action(context, view, belief, kind, allowed, hint,
                                                                started + DECISION_BUDGET)
                    chosen = next(c for c in allowed if c.action_id == data["action_id"])
                    summary, source = str(data.get("reasoning_summary") or ""), self._source(kind, view)
                except LLMUnavailable as exc:
                    detail = str(exc)
                except (KeyError, StopIteration, TypeError):
                    detail = "the model answered outside the legal options"
            else:
                detail = "no model configured"
            if chosen is None:
                planned = self._plan_fallback(kind, allowed, hint)
                chosen = planned or policy.fallback_choice(kind, view, belief, allowed, hint)
                source = "fallback"
                self.say(f"[wolf] {kind}: FALLBACK to {'the plan' if planned else 'belief policy'} ({detail})")

        self._count("llm" if source == "plan" else source, usd)  # stats count model decisions; the log says who
        reason = policy.public_reason(kind, view, chosen.seat, summary)  # our own public output only
        self.log.write(
            game=context.session_id, seat=view.me, role=view.role, day=view.day, kind=kind, source=source,
            tier=tier, usd=round(usd, 5), seconds=round(seconds, 2), chosen=chosen.action_id, detail=detail,
            reason=reason, alive=list(view.alive), checks={str(s): w for s, w in view.checks.items()} or None,
            plan_day=self._plan_day(), **self._facts(view, votes=True),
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
        window_end = None if view.messaging_seconds_left is None else self.clock() + view.messaging_seconds_left
        self._maybe_plan(context, view, compute_belief(view, self._claims))
        try:
            data, tier, usd, seconds = self._ask_message(context, view, window, window_end)
        except LLMUnavailable as exc:
            self.say(f"[wolf] message: using the scripted line ({exc})")
            return self._scripted_message(context, view, window, str(exc))
        self._count("llm", usd)
        source = self._source("message", view)

        decision = self._build_message(view, data)
        self.log.write(game=context.session_id, seat=view.me, role=view.role, day=view.day, kind="message",
                       source=source, tier=tier, usd=round(usd, 5), seconds=round(seconds, 2),
                       chosen="send" if decision is not TERMINATE_MESSAGING else "end",
                       text=getattr(decision, "content", None), to=getattr(decision, "recipients", None) or None,
                       plan_day=self._plan_day(), **self._facts(view))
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
        named_me = len({m.sender for m in self._chat if m.day == view.day and m.sender != view.me and not m.recipients
                        and re.search(rf"player\s*{view.me}\b", m.text, re.IGNORECASE)})
        lines = policy.fallback_messages(view, belief, policy.ally_target_hint(view, self._private_to_me(view)), named_me)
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

    # -- plans --------------------------------------------------------------------------

    def _maybe_plan(self, context, view: WolfView, belief: Belief) -> None:
        """Ask the orchestrator for a plan at this day's first daytime decision, and once more
        that day if a new seer claim appears or this seat comes under pressure."""
        if self.planner is None or (view.sub_phase or "").startswith("night"):
            return
        left = view.messaging_seconds_left
        if left is not None and left < MIN_SECONDS_TO_PLAN:
            return
        made = self._plans_by_day.get(view.day, 0)
        pressure = belief.accusations_today.get(view.me, 0)
        plan = self._plan
        if plan is not None and plan.point.get("day") == view.day:
            new_claimant = bool(set(belief.seer_claimants) - set(plan.point.get("claimants", ())))
            new_pressure = pressure >= 2 > plan.point.get("pressure", 0)
            if made >= MAX_PLANS_PER_DAY or not (new_claimant or new_pressure):
                return
        elif made >= MAX_PLANS_PER_DAY:
            return  # this day's attempts failed; play on without a fresh plan
        self._plans_by_day[view.day] = made + 1
        point = {"day": view.day, "claimants": list(belief.seer_claimants), "pressure": pressure}
        extra = {"instructions": (
            f"Write this seat's plan for the rest of day {view.day} (discussion and vote) and the night after it. "
            + ("This is a revision: something changed since your last plan (see previous_plan)." if plan and plan.point.get("day") == view.day else "")
        )}
        if plan is not None:
            extra["previous_plan"] = plan.data
        timeout = PLAN_TIMEOUT if left is None else max(8.0, min(PLAN_TIMEOUT, left - 15.0))
        made_plan = self.planner.make(
            game_id=context.session_id, kind="day", system=prompts.planner_blocks(view.role),
            user=self._situation("plan", view, belief, [], extra), extra=prompts.plan_properties(), point=point,
            effort="medium", timeout=timeout, log_fields={"seat": view.me, "role": view.role, "day": view.day},
        )
        if made_plan is not None:
            self._plan = made_plan
            self._count("plan", made_plan.usd)

    def _plan_text(self) -> str | None:
        return self._plan.render() if self._plan is not None else None

    def _plan_day(self) -> int | None:
        return self._plan.point.get("day") if self._plan is not None else None

    def _plan_target(self, kind: str) -> int | None:
        if self._plan is None:
            return None
        target = self._plan.get("vote_target" if kind == policy.DAY_VOTE else "night_target")
        return target if isinstance(target, int) and not isinstance(target, bool) else None

    def _plan_fallback(self, kind: str, allowed, hint: int | None):
        """The plan's target when the model gave no answer, unless an ally named tonight's kill."""
        if kind == policy.NIGHT_KILL and hint is not None:
            return None
        target = self._plan_target(kind)
        return next((c for c in allowed if c.seat is not None and c.seat == target), None)

    def _source(self, kind: str, view: WolfView) -> str:
        """Log label for a model decision: "plan" when the orchestrator made it itself (a critical day,
        the seer's news), "llm" for the executor, as in the Pokémon log."""
        if self.planner is not None and self._route(kind, view)[0] == self.planner.tier:
            return "plan"
        return "llm"

    def _route(self, kind: str, view: WolfView) -> tuple[str, str]:
        if self.planner is None:
            return policy.route(kind, view)
        return policy.plan_route(kind, view, self.planner.tier, self.config.executor_tier)

    # -- model calls ------------------------------------------------------------------

    def _ask_action(self, context, view: WolfView, belief: Belief, kind: str, allowed, hint, deadline: float):
        left = deadline - self.clock()
        if left < MIN_SECONDS_FOR_MODEL:
            raise LLMUnavailable("no time left for a model call")
        ids = [c.action_id for c in allowed]
        tier, effort = self._route(kind, view)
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
            effort=effort, timeout=min(DECISION_TIMEOUT, left / 2), plan=self._plan_text(),  # a retry fits too
        )
        result = self.llm.ask(request)
        return result.data, result.tier, result.usd, result.seconds

    def _ask_message(self, context, view: WolfView, window: _Window, window_end: float | None):
        belief = compute_belief(view, self._claims)
        tier, effort = self._route("message", view)
        legal_to = [{"id": str(s), "label": f"private message to Player{s}"} for s in view.allies if s in view.alive]
        instructions = (
            "Discussion window: send ONE short message, or end your part. "
            f"You have {self._max_messages(view) - window.sent} message(s) left this window."
        )
        if view.role == "wolf" and legal_to and not window.whispered:
            planned = self._plan_target(policy.NIGHT_KILL)
            instructions += (
                " Your ally is alive and has not heard tonight's target: send a PRIVATE message now "
                f"(recipient {legal_to[0]['id']}) naming the player to kill tonight, e.g. 'Night target: Player3.'"
                + (f" Your plan's target is Player{planned}." if planned is not None else "")
            )
        elif self._plan is not None and self._plan.get("say"):
            instructions += (
                " Your plan has lines in \"say\": send the next one you have not used, adapted to what was just "
                "said, unless the new chat makes it wrong."
            )
        extra = {
            "instructions": instructions,
            "messages_sent_this_window": window.sent,
            "private_recipients_allowed": [int(x["id"]) for x in legal_to],
        }
        if window_end is None:
            timeout, retries = DECISION_TIMEOUT, 1
        else:  # the window's own clock, after any plan that ran first; no SDK retry past it
            timeout, retries = min(DECISION_TIMEOUT, window_end - self.clock() - 4.0), 0
            if timeout < MIN_SECONDS_FOR_MODEL:
                raise LLMUnavailable("the discussion window is nearly over")
        request = AskRequest(
            game_id=context.session_id, kind="message", tier=tier, system=prompts.system_blocks(view.role),
            user=self._situation("message", view, belief, [], extra), schema=prompts.message_schema(),
            effort=effort, timeout=timeout, max_retries=retries, plan=self._plan_text(),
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
            "wolves_left_est": view.wolves_alive_est, "critical_day": policy.critical_day(view),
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
        self.role = view.role or self.role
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
        if game != GAME_TYPE or game not in self.config.allowed_games:
            raise RuntimeError(f"this agent only plays werewolf (ALLOWED_GAMES={sorted(self.config.allowed_games)}), got {game!r}")
