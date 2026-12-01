"""The Pokémon VGC doubles draft agent: the orchestrator plans, Haiku executes, code keeps it legal and on time.

Who decides, phase by phase:

- Draft (15 s per pick). At our first pick the orchestrator ranks the pool, sets the
  archetype and makes that pick. It runs on Sonnet whatever PLANNER_TIER says, because
  Opus is too slow for the clock. Haiku makes the later picks with the ranking. Fallback:
  the ranking's first available card, else the first legal pick.
- Team Preview (85 s, not taken from the battle bank). The orchestrator (PLANNER_TIER,
  Opus by default) chooses the lineup and writes the battle plan. Fallback: Haiku without
  a plan, then the first four of the roster.
- Battle (50 s per decision out of a 7-minute bank). Haiku plays each turn with the plan,
  a board summary and damage estimates (``board.py``). The orchestrator (Sonnet) replans
  and plays the turn itself after a faint, every few turns, and every turn of the endgame,
  while the bank allows it. Fallback: the best-damage move per slot. A turn with only one
  option per slot is played without a model.

The public ``reasoning_summary`` of a draft pick is shown to the opponent, so it is a
code-written line that gives nothing away.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from altruagent import DecisionContext, GameState, WithReasoning
from examples.llm import pokemon
from examples.llm.base import InvalidChoice, UnsupportedStructuredAction, object_schema
from gamecore.config import POKEMON_GAME, Config
from gamecore.execute import MIN_ATTEMPT_SECONDS, decide
from gamecore.llm import LLM, AskRequest, LLMUnavailable
from gamecore.plan import Plan, Planner
from gamecore.telemetry import DecisionLog

from . import prompts
from .board import Board, SetBook
from .calc import ident, norm_stats
from .search import Lookahead, lookahead

SNAKE = "ABBAABBAABBA"  # draft order, by pick number
DRAFT_SECONDS = 11.0  # of the 15 s pick clock
DRAFT_PLAN_SECONDS = 7.5
PREVIEW_SECONDS = 70.0  # of the 85 s before the platform picks a random lineup
PREVIEW_PLAN_SECONDS = 50.0
TURN_SECONDS = 40.0  # of the 50 s before the platform plays a random move
DECISION_MARGIN = 8.0  # kept back from decision_seconds_left for the round trip
BANK_SECONDS = 420.0
BANK_RESERVE = 45.0  # model time never takes the bank below this
PLAN_MIN_BANK = 150.0  # the orchestrator runs mid-battle only while the bank has this much
BATTLE_PLAN_SECONDS = 22.0
EXECUTOR_SECONDS = 20.0
MIN_SECONDS_TO_PLAN = 15.0
REPLAN_EVERY = 4  # turns
FAST_PLANNER_TIER = "main"  # draft and battle replans: the clock rules out the slowest tier
REASON_CHARS = 200
_PLAYED_FIELDS = ("pick_now", "bring", "leads", "slot_0", "slot_1")  # one-off moves, not guidance
FIRST_TURN_MOVES = frozenset({"fakeout", "firstimpression", "matblock"})
PROTECT_MOVES = frozenset({"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap",
                           "burningbulwark", "obstruct", "maxguard"})


@dataclass
class _Outcome:
    move: object = None
    source: str = "fallback"
    tier: str | None = None
    usd: float = 0.0
    seconds: float = 0.0
    detail: str = ""
    reason: str | None = None


@dataclass
class PokemonAgent:
    llm: LLM | None
    config: Config
    planner: Planner | None = None
    log: DecisionLog = field(default_factory=lambda: DecisionLog(None))
    say: Callable[[str], None] = print
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        self._sets = SetBook()
        self._draft_plan: Plan | None = None
        self._draft_plan_attempts = 0
        self._plan: Plan | None = None  # the battle plan, from Team Preview on
        self._plan_attempt_turn: int | None = None
        self._bank_used = 0.0  # our own estimate, when the server does not report the bank
        self._entered: dict[str, int] = {}  # our active species -> the turn it was first seen on the field
        self._protected: dict[str, int] = {}  # species -> the turn we last chose a Protect-like move for it
        self._foe_entered: dict[str, int] = {}  # their active species -> the turn it was first seen on the field
        self._samples: dict[str, object] = {}  # first payload of each phase, saved for parser regression tests
        self._brought: set[str] = set()  # the lineup we sent at Team Preview
        self.stats = {"llm": 0, "plan": 0, "fallback": 0, "forced": 0, "usd": 0.0}

    @property
    def _model_on(self) -> bool:
        return self.llm is not None and self.config.llm_enabled

    def choose_action(self, state: GameState, context: DecisionContext):
        started = self.clock()
        game = (context.game_type or "").lower()
        if not game.startswith(POKEMON_GAME) or game not in self.config.allowed_games:
            raise RuntimeError(f"this agent only plays {POKEMON_GAME} (ALLOWED_GAMES={sorted(self.config.allowed_games)}), got {game!r}")
        if not state.legal_actions:
            raise InvalidChoice("choose_action was called with no legal actions.")
        observation = state.raw.get("observation") if isinstance(state.raw.get("observation"), dict) else {}
        self._sets.learn(observation, context.agent_id)
        first = state.legal_actions[0]
        self._save_sample(context, first.action_id.split(":", 1)[0], observation, first.input)
        if first.action_id == "select_lineup":
            return self._lineup(state, context, observation, started)
        if first.action_id == "doubles_turn":
            return self._turn(state, context, observation, started)
        if all(str(a.action_id).startswith("draft_pick") for a in state.legal_actions):
            return self._draft(state, context, observation, started)
        raise UnsupportedStructuredAction(f"no Pokémon handler for the action {first.action_id!r}")

    # -- draft ------------------------------------------------------------------------------

    def _draft(self, state: GameState, context: DecisionContext, obs: dict, started: float):
        by_card = {}
        for action in state.legal_actions:
            template = action.input.get("action") if isinstance(action.input.get("action"), dict) else {}
            by_card[str(template.get("card_id") or str(action.action_id).split(":", 1)[-1])] = action
        ids = list(by_card)
        deadline = started + DRAFT_SECONDS
        pick_number = obs.get("pick_number")
        user = self._draft_situation(obs, context, ids)
        out = _Outcome()
        if len(ids) == 1:
            out.move, out.source = ids[0], "forced"
        elif self._model_on:
            if self.planner is not None and self._draft_plan is None and self._draft_plan_attempts < 2:
                self._draft_plan_attempts += 1
                plan = self.planner.make(
                    game_id=context.session_id, kind="draft", system=prompts.planner_blocks("draft"), user=user,
                    extra=prompts.draft_plan_properties(ids), point={"pick": pick_number}, effort="low",
                    timeout=max(1.0, min(DRAFT_PLAN_SECONDS, deadline - self.clock() - 3.0)), max_tokens=4000,
                    tier=FAST_PLANNER_TIER, log_fields={"game_type": context.game_type},
                )
                if plan is not None:
                    self._draft_plan = plan
                    self._count("plan", plan.usd)
                    if plan.get("pick_now") in by_card:
                        out = _Outcome(plan.get("pick_now"), "plan", plan.tier, plan.usd, plan.seconds)
            if out.move is None:
                def build(answer: dict) -> str:
                    if answer.get("card_id") not in by_card:
                        raise InvalidChoice(f"card_id must be one of {ids}")
                    return answer["card_id"]

                request = self._request(context, "draft_pick", "draft", user,
                                        object_schema({"card_id": {"type": "string", "enum": ids}}), effort="low")
                out = self._execute(request, build, deadline, out)
        if out.move is None:
            ranking = self._draft_plan.get("ranking", []) if self._draft_plan else []
            out.move = next((card for card in ranking if card in by_card), ids[0])
        if out.source in ("llm", "fallback", "forced"):
            self._count(out.source, out.usd if out.source == "llm" else 0.0)
        species = (_obs_card(obs, out.move) or {}).get("species") or out.move
        self._write(context, "draft_pick", out, started, chosen=out.move, pick=pick_number)
        return WithReasoning(by_card[out.move], f"Drafted {species}.")

    def _draft_situation(self, obs: dict, context: DecisionContext, ids: list[str]) -> str:
        cards = {str(c.get("card_id")): c for c in obs.get("available_cards") or [] if isinstance(c, dict)}
        return prompts.situation(
            decision="draft_pick", pick_number=obs.get("pick_number"), picks_remaining=obs.get("picks_remaining"),
            opponent_picks_before_your_next=_opponent_picks_before_next(obs, context.agent_id),
            your_roster=[self._sets.public_set(s) for s in sorted(self._sets.ours)],
            opponent_roster=[self._sets.public_set(s) for s in sorted(self._sets.theirs)],
            available_cards=[_card(cards.get(card_id) or {"card_id": card_id}) for card_id in ids],
        )

    # -- team preview -------------------------------------------------------------------------

    def _lineup(self, state: GameState, context: DecisionContext, obs: dict, started: float):
        choice = pokemon.lineup_choice(state.legal_actions[0], state)  # validates the template
        roster = choice.prompt["roster"]
        deadline = started + PREVIEW_SECONDS
        user = prompts.situation(
            decision="select_lineup", instructions=choice.prompt.get("instructions"),
            your_roster=[self._roster_entry(e) for e in obs.get("your_roster") or [{"species": s} for s in roster]],
            opponent_roster=[self._roster_entry(e) for e in obs.get("opponent_roster") or []],
            roster_ids=roster,
        )
        out = _Outcome()
        if self._model_on:
            if self.planner is not None:
                plan = self.planner.make(
                    game_id=context.session_id, kind="preview", system=prompts.planner_blocks("preview"), user=user,
                    extra=prompts.preview_plan_properties(roster), point={"turn": 0, "faints": [0, 0]},
                    effort="medium", timeout=max(1.0, min(PREVIEW_PLAN_SECONDS, deadline - self.clock() - 15.0)),
                    log_fields={"game_type": context.game_type},
                )
                if plan is not None:
                    self._plan = plan
                    self._count("plan", plan.usd)
                    try:
                        out = _Outcome(choice.build(plan.data), "plan", plan.tier, plan.usd, plan.seconds)
                    except InvalidChoice as exc:
                        out.detail = f"plan lineup invalid: {exc}"
            if out.move is None:
                request = self._request(context, "select_lineup", "preview", user, choice.schema, effort="medium")
                out = self._execute(request, choice.build, deadline, out)
        if out.move is None:
            out.move = choice.fallback()
        if out.source in ("llm", "fallback"):
            self._count(out.source, out.usd if out.source == "llm" else 0.0)
        self._brought = {ident(s) for s in out.move.get("bring") or []}
        self._write(context, "select_lineup", out, started, chosen=out.move)
        return WithReasoning(out.move, "Lineup chosen for this matchup.")

    def _roster_entry(self, entry: object) -> dict:
        entry = entry if isinstance(entry, dict) else {}
        species = entry.get("species") or entry.get("name")
        known = self._sets.get(species)
        out = {"species": ident(species), "types": [ident(t) for t in entry.get("types") or known.get("types") or []]}
        base = norm_stats(entry.get("base_stats") or known.get("base_stats"))
        if base:
            out["base_stats"] = base
        return {**out, **{k: v for k, v in self._sets.public_set(species).items() if k != "species"}}

    # -- battle ---------------------------------------------------------------------------------

    def _turn(self, state: GameState, context: DecisionContext, obs: dict, started: float):
        action = state.legal_actions[0]
        choice = pokemon.doubles_choice(action, state)  # validates the template
        slots = sorted(action.input["action"]["slots"], key=lambda slot: slot.get("slot", 0))
        board = Board.parse(obs, self._sets, self._brought)
        actives = [ident((slot.get("active") or {}).get("species")) for slot in slots]
        self._entered = {s: self._entered.get(s, board.turn) for s in actives if s}
        foes = [ident((summary or {}).get("species")) for summary in board.theirs]
        self._foe_entered = {s: self._foe_entered.get(s, board.turn) for s in foes if s}
        fails: set[tuple[int, int]] = set()
        for number, shown_slot in enumerate(choice.prompt["slots"]):
            raw = slots[number]["options"]
            shown_slot["options"] = [self._note(actives[number], board.turn, board.annotate(number, raw[i], shown))
                                     for i, shown in enumerate(shown_slot["options"])]
            fails |= {(number, i) for i, o in enumerate(shown_slot["options"]) if "FAILS" in str(o.get("note", ""))}
        search, search_note = None, ""
        try:
            search = lookahead(board, slots, fails=fails,
                               foe_first_turn=tuple(bool(s) and self._foe_entered.get(s) == board.turn for s in foes))
        except Exception as exc:  # noqa: BLE001 - the search is advice; the turn goes on without it, and the log says why
            search_note = f"lookahead failed: {exc!r}"

        decision_left = _number(board.clock.get("decision_seconds_left"), 45.0)
        bank_left = _number(board.clock.get("bank_seconds_left"), BANK_SECONDS - self._bank_used)
        deadline = started + max(0.0, min(TURN_SECONDS, decision_left - DECISION_MARGIN, bank_left - BANK_RESERVE))
        out = _Outcome(detail=search_note)
        forced = all(sum(1 for o in s["options"] if o.get("type") != "pass") <= 1 for s in slots)
        if forced:
            out.source = "forced"
        elif self._model_on and deadline - self.clock() >= MIN_ATTEMPT_SECONDS:
            user = self._battle_situation(board, choice, decision_left, bank_left, search)
            out = self._maybe_replan(context, board, choice, user, bank_left, deadline)
            if out.move is None:
                request = self._request(context, "doubles_turn", "battle", user, choice.schema, effort="medium")
                out = self._execute(request, choice.build, deadline, out)
        elif self._model_on:
            out.detail = "no time left on the clock"
        if out.move is None:
            out.move = self._fallback_move(choice, board, slots, search)
        if out.source in ("llm", "fallback", "forced"):
            self._count(out.source, out.usd if out.source == "llm" else 0.0)
        self._bank_used += self.clock() - started
        for number, species in enumerate(actives):
            slot_move = out.move.get(f"slot_{number}") if isinstance(out.move, dict) else None
            if species and isinstance(slot_move, dict) and ident(slot_move.get("move_id")) in PROTECT_MOVES:
                self._protected[species] = board.turn
        top = search.lines[0] if search and search.lines else None
        self._write(context, "doubles_turn", out, started, chosen=out.move, turn=board.turn,
                    clock={"decision": decision_left, "bank": round(bank_left)},
                    plan_turn=self._plan.point.get("turn") if self._plan else None,
                    lookahead_top=top.describe if top else None,
                    followed_lookahead=bool(top) and _same_move(choice, top.answer, out.move))
        reason = out.reason or ("Following the battle plan." if out.source == "plan" else "Best expected damage this turn.")
        return WithReasoning(out.move, reason)

    def _note(self, species: str, turn: int, option: dict) -> dict:
        """Flag moves the server lists but that will fail: first-turn-only moves after the first
        turn, and a Protect right after a Protect."""
        move_id = ident(option.get("move_id"))
        if option.get("type") != "move" or not species:
            return option
        if move_id in FIRST_TURN_MOVES and self._entered.get(species, turn) < turn:
            return {**option, "note": "FAILS: only works on this Pokémon's first turn on the field"}
        if move_id in PROTECT_MOVES and self._protected.get(species) == turn - 1:
            return {**option, "note": "likely FAILS: this Pokémon used a Protect move last turn"}
        return option

    def _maybe_replan(self, context, board: Board, choice, user: str, bank_left: float, deadline: float) -> _Outcome:
        """Replan (and play this turn) after a faint, every few turns, or every turn of the endgame."""
        out = _Outcome()
        if self.planner is None or bank_left < PLAN_MIN_BANK or self._plan_attempt_turn == board.turn:
            return out
        faints = list(board.fainted())
        ours_left, theirs_left = board.remaining()
        plan = self._plan
        due = (plan is None or plan.point.get("faints") != faints
               or board.turn - int(plan.point.get("turn") or 0) >= REPLAN_EVERY
               or (ours_left <= 2 and theirs_left <= 2))
        left = deadline - self.clock()
        if not due or left < MIN_SECONDS_TO_PLAN:
            return out
        self._plan_attempt_turn = board.turn
        new = self.planner.make(
            game_id=context.session_id, kind="battle", system=prompts.planner_blocks("battle"), user=user,
            extra=prompts.battle_plan_properties(choice.schema["properties"]["slot_0"]),
            point={"turn": board.turn, "faints": faints}, effort="low",
            timeout=min(BATTLE_PLAN_SECONDS, left - 5.0), max_tokens=6000, tier=FAST_PLANNER_TIER,
            log_fields={"game_type": context.game_type, "turn": board.turn},
        )
        if new is None:
            return out
        self._plan = new
        self._count("plan", new.usd)
        try:
            return _Outcome(choice.build(new.data), "plan", new.tier, new.usd, new.seconds)
        except InvalidChoice as exc:
            out.detail = f"plan move invalid: {exc}"
            return out

    @staticmethod
    def _fallback_move(choice, board: Board, slots: list[dict], search: Lookahead | None) -> dict:
        """The lookahead's best line, else the best-damage move per slot, else the smoke agent's move."""
        for answer in ([search.lines[0].answer] if search and search.lines else []) + [board.best_answer(slots)]:
            try:
                return choice.build(answer)
            except InvalidChoice:
                continue
        return choice.fallback()

    def _battle_situation(self, board: Board, choice, decision_left: float, bank_left: float,
                          search: Lookahead | None = None) -> str:
        return prompts.situation(
            decision="doubles_turn", board=board.prompt(), slots=choice.prompt["slots"],
            lookahead=search.prompt() if search else None,
            instructions=choice.prompt["instructions"], target_legend=choice.prompt.get("target_legend"),
            your_sets={s: self._sets.public_set(s) for s in sorted(self._sets.ours)},
            their_sets={s: self._sets.public_set(s) for s in sorted(self._sets.theirs)},
            clock={"decision_seconds_left": round(decision_left), "bank_seconds_left": round(bank_left)},
        )

    # -- shared ----------------------------------------------------------------------------------

    def _save_sample(self, context, phase: str, observation: dict, action_input: dict) -> None:
        """Keep the first payload of each phase in ``<log dir>/samples/`` (game state only: no keys, no chat),
        so the parser can be checked against real payloads. Never lets a write problem cost a move."""
        if phase in self._samples or self.log.path is None:
            return
        self._samples[phase] = {"observation": observation, "action_input": action_input}
        try:
            folder = self.log.path.parent / "samples"
            folder.mkdir(parents=True, exist_ok=True)
            name = f"pokemon-{context.session_id}-{(context.agent_id or 'seat')[:8]}.json"
            (folder / name).write_text(json.dumps(self._samples, ensure_ascii=False, default=str), encoding="utf-8")
        except OSError as exc:
            self.say(f"[pokemon] could not save a payload sample: {exc}")

    def _request(self, context, kind: str, phase: str, user: str, schema: dict, *, effort: str) -> AskRequest:
        plan = self._draft_plan if phase == "draft" else self._plan
        return AskRequest(
            game_id=context.session_id, kind=kind, tier=self.config.executor_tier, system=prompts.system_blocks(phase), user=user,
            schema=schema, max_tokens=4000, effort=effort, timeout=EXECUTOR_SECONDS, max_retries=0,  # on a clock
            plan=plan.render(omit=_PLAYED_FIELDS) if plan is not None else None,
        )

    def _execute(self, request: AskRequest, build, deadline: float, out: _Outcome) -> _Outcome:
        try:
            decided = decide(self.llm, request, build, deadline=deadline, clock=self.clock)
        except LLMUnavailable as exc:
            out.detail = "; ".join(part for part in (out.detail, str(exc)) if part)
            self.say(f"[pokemon] {request.kind}: FALLBACK ({out.detail})")
            return out
        summary = " ".join(str(decided.answer.get("reasoning_summary") or "").split())[:REASON_CHARS] or None
        return _Outcome(decided.move, "llm", decided.tier, decided.usd, decided.seconds, out.detail, summary)

    def _count(self, source: str, usd: float) -> None:
        self.stats[source] = self.stats.get(source, 0) + 1
        self.stats["usd"] += usd

    def _write(self, context, kind: str, out: _Outcome, started: float, **fields) -> None:
        self.log.write(game=context.session_id, game_type=context.game_type, kind=kind, source=out.source,
                       tier=out.tier, usd=round(out.usd, 5), seconds=round(self.clock() - started, 2),
                       detail=out.detail or None, **fields)


def _same_move(choice, answer: dict, move: object) -> bool:
    try:
        return choice.build(answer) == move
    except InvalidChoice:
        return False


def _number(value: object, default: float) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _card(card: dict) -> dict:
    out = {k: card[k] for k in ("card_id", "species", "item", "ability", "nature", "moves") if card.get(k)}
    evs = {k: v for k, v in norm_stats(card.get("evs")).items() if v}
    if evs:
        out["evs"] = evs
    return out


def _obs_card(obs: dict, card_id: str) -> dict | None:
    return next((c for c in obs.get("available_cards") or [] if isinstance(c, dict) and c.get("card_id") == card_id), None)


def _opponent_picks_before_next(obs: dict, me: str | None) -> int | None:
    """How many picks the opponent makes between this pick and our next one (None: this is our last)."""
    number, first = obs.get("pick_number"), obs.get("first_drafter")
    if not isinstance(number, int) or not first or number < 1:
        return None
    mine = "A" if first == me else "B"
    later = SNAKE[number:]
    return later.index(mine) if mine in later else None
