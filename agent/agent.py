"""The agent the runtime plays with: one per match, chosen by the game type.

`python -m agent --tournament` / `--match` call `create_agent()` once per match
(in that match's worker process). The router builds the real agent on the first
decision, when the game type is known:

- `werewolf`                  -> wolfagent (orchestrator plans each day, Haiku executes)
- `pokemon_vgc_doubles_draft` -> pokeagent (orchestrator drafts, picks the lineup and
                                 replans; Haiku plays the turns)
- any other allowed game      -> gamecore.generic (plan + pick from the legal list)

Only the games named in ALLOWED_GAMES are ever started (altruagent/official.py);
the router refuses anything else as a second check.

Safety net: if a game agent raises, the runtime would fail the whole match and the
seat would stop playing (a Pokémon seat then forfeits when its clock bank runs out).
So the router logs the error and plays the starter's smoke-agent move instead, which
is always legal; only if that fails too does the original error propagate. At the end
of a game the router writes one ``kind="result"`` line to the decision log
(``python -m gamecore.report`` reads them).
"""

from __future__ import annotations

import sys
import traceback
from collections.abc import Callable

from dotenv import load_dotenv

from altruagent import TERMINATE_MESSAGING, DecisionContext, GameState
from altruagent.worker import game_outcome
from examples import smoke_agent
from gamecore.config import POKEMON_GAME, Config, load_config
from gamecore.telemetry import DecisionLog


def _build(game_type: str, config: Config):
    if game_type == "werewolf":
        from wolfagent.factory import build_agent

        return build_agent(config)
    if game_type.startswith(POKEMON_GAME):
        from pokeagent.factory import build_agent

        return build_agent(config)
    from gamecore.factory import build_brain
    from gamecore.generic import GenericAgent

    brain = build_brain(config, game_type)
    return GenericAgent(llm=brain.llm, config=config, planner=brain.planner, log=brain.log)


class GameRouter:
    """Delegates every runtime call to the game's own agent, built on first use."""

    def __init__(self, config: Config | None = None, build: Callable[[str, Config], object] = _build) -> None:
        load_dotenv()  # no-op if already loaded; never overrides real env vars
        self.config = config or load_config()
        self._build = build
        self.agent: object | None = None
        self._game: str | None = None
        self.errors = 0  # decisions the safety net had to play

    def _agent_for(self, context: DecisionContext):
        game = (context.game_type or "").lower()
        if game not in self.config.allowed_games:
            raise RuntimeError(f"{game!r} is not in ALLOWED_GAMES={sorted(self.config.allowed_games)}")
        if self.agent is None:
            self.agent, self._game = self._build(game, self.config), game
        elif game != self._game:
            raise RuntimeError(f"this match's agent plays {self._game!r}, not {game!r}")
        return self.agent

    def choose_action(self, state: GameState, context: DecisionContext):
        agent = self._agent_for(context)
        try:
            return agent.choose_action(state, context)
        except Exception as exc:  # noqa: BLE001 - logged, then a legal move is played instead
            self._report_error("choose_action", exc, context)
            try:
                return smoke_agent.choose_action(state, context)
            except Exception:  # noqa: BLE001 - nothing safe to play: keep the original error
                raise exc from None

    def choose_message(self, state: GameState, context: DecisionContext):
        method = getattr(self._agent_for(context), "choose_message", None)
        if method is None:
            return TERMINATE_MESSAGING
        try:
            return method(state, context)
        except Exception as exc:  # noqa: BLE001 - logged; ending our part of the discussion is always legal
            self._report_error("choose_message", exc, context)
            return TERMINATE_MESSAGING

    def on_action_result(self, result: dict, context: DecisionContext) -> None:
        method = getattr(self.agent, "on_action_result", None)
        if method is not None:
            method(result, context)

    def on_game_end(self, final_state: GameState, context: DecisionContext) -> None:
        """One result line per game: outcome, score, role (Werewolf) and how the decisions were made."""
        agent = self.agent
        result = final_state.final_result or {}
        score = result.get("your_return")
        if score is None:
            score = (final_state.returns or {}).get(context.agent_id)
        self._log().write(
            game=context.session_id, game_type=context.game_type, kind="result",
            outcome=game_outcome(final_state, context.agent_id), score=score,
            termination=final_state.termination_reason, role=getattr(agent, "role", None),
            seat=context.seat_position, stats=getattr(agent, "stats", None), errors=self.errors,
        )

    def _log(self) -> DecisionLog:
        log = getattr(self.agent, "log", None)
        return log if isinstance(log, DecisionLog) else DecisionLog(self.config.log_path)

    def _report_error(self, where: str, exc: Exception, context: DecisionContext) -> None:
        self.errors += 1
        frames = traceback.extract_tb(exc.__traceback__)[-3:]
        trace = " <- ".join(f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno}" for f in reversed(frames))
        print(f"[agent] {where} raised {exc!r} at {trace}; playing a safe legal move instead", file=sys.stderr, flush=True)
        self._log().write(game=context.session_id, game_type=context.game_type, kind="error", source="fallback",
                          detail=f"{where}: {exc!r}", trace=trace)


def create_agent() -> GameRouter:
    return GameRouter()
