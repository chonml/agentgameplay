"""``python -m bench``: run the graded positions through the real agents and Claude.

    python -m bench --dry-run                         # $0: model off, checks every position runs
    python -m bench --executor fast,main --yes-spend  # REAL Claude calls: compare executor tiers
    python -m bench --only pk- --repeat 2 --yes-spend # a subset, each position twice

Each position is one decision through the production code path (prompts, guardrails,
orchestrator plan and executor routing, Pokémon lookahead), scored 1 (best), 0.5
(acceptable) or 0 (mistake). Spend goes through the ledger and the governor like any game.
Results are appended to ``.logs/bench.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

from dotenv import load_dotenv

from altruagent import DecisionContext
from gamecore.config import POKEMON_GAME, load_config
from gamecore.factory import build_brain
from gamecore.ledger import Ledger
from gamecore.plan import Planner
from gamecore.telemetry import DecisionLog
from pokeagent.agent import PokemonAgent
from wolfagent.agent import WerewolfAgent

from .positions import ALL, Position

RESULTS = Path(".logs/bench.jsonl")


def run_one(position: Position, config, brain, tag: str) -> dict:
    quiet = DecisionLog(None)
    planner = None
    if brain.planner is not None:
        planner = Planner(brain.llm, tier=config.planner_tier, log=quiet, say=lambda _m: None)
    if position.game == "werewolf":
        agent = WerewolfAgent(llm=brain.llm, config=config, log=quiet, say=lambda _m: None, planner=planner)
        game_type = "werewolf"
    else:
        agent = PokemonAgent(llm=brain.llm, config=config, planner=planner, log=quiet, say=lambda _m: None)
        game_type = POKEMON_GAME
    position.prepare(agent)
    context = DecisionContext(session_id=f"bench-{position.id}-{tag}", tournament_id=None, game_type=game_type,
                              agent_id="me", seat_position=position.seat)
    started = time.monotonic()
    state = position.state()
    try:
        decision = (agent.choose_message if position.message else agent.choose_action)(state, context)
        score, note = position.grade(decision)
    except Exception as exc:  # noqa: BLE001 - a crash is a failed position, reported with its cause
        score, note = 0.0, f"CRASH {exc!r}"
    stats = getattr(agent, "stats", {})
    return {"id": position.id, "game": position.game, "hard": position.hard, "score": score, "note": note,
            "seconds": round(time.monotonic() - started, 1), "usd": round(stats.get("usd", 0.0), 5),
            "fallback": stats.get("fallback", 0)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__.splitlines()[0])
    parser.add_argument("--executor", default="fast", help="comma-separated executor tiers to compare")
    parser.add_argument("--only", default="", help="run only positions whose id starts with this")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--no-plan", action="store_true", help="run without the orchestrator")
    parser.add_argument("--dry-run", action="store_true", help="model off: check every position runs ($0)")
    parser.add_argument("--yes-spend", action="store_true", help="confirm that real Claude calls may be made")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.yes_spend:
        parser.error("this makes real Claude calls; add --yes-spend (or use --dry-run)")

    load_dotenv()
    base = load_config()
    positions = [p for p in ALL if p.id.startswith(args.only)]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(base.ledger_path)
    for tier in args.executor.split(","):
        config = replace(base, executor_tier=tier.strip(), llm_enabled=not args.dry_run, planning=not args.no_plan)
        brain = build_brain(config, POKEMON_GAME)
        spent_before = ledger.total_usd()
        jobs = [(p, f"{tier}-{stamp}-{r}") for r in range(args.repeat) for p in positions]
        with ThreadPoolExecutor(max_workers=6) as pool:
            run = partial(run_one, config=config, brain=brain)
            results = list(pool.map(lambda job, run=run: run(job[0], tag=job[1]), jobs))
        spent = ledger.total_usd() - spent_before
        by_game = defaultdict(list)
        print(f"\n=== executor={tier} planning={config.planning} model={'off' if args.dry_run else 'on'}")
        for result in results:
            by_game[result["game"] + (" hard" if result["hard"] else "")].append(result["score"])
            print(f"  {result['score']:.1f}  {result['id']:<26} {result['seconds']:>5}s  {result['note'][:110]}")
        for game, scores in by_game.items():
            print(f"  {game}: {sum(scores):.1f} / {len(scores)}  ({sum(scores) / len(scores):.0%})")
        print(f"  spend ${spent:.3f}, fallbacks {sum(r['fallback'] for r in results)}")
        with open(RESULTS, "a", encoding="utf-8") as handle:
            for result in results:
                handle.write(json.dumps({"run": stamp, "executor": tier, "planning": config.planning, **result}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
