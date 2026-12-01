"""``python -m wolfagent.sim``: play many offline games and print a report.

    python -m wolfagent.sim --games 300 --opponents heuristic
    python -m wolfagent.sim --games 100 --agent random      # baseline: random play
    python -m wolfagent.sim --games 100 --self-play         # every seat is our agent

The default agent runs the belief-tracker policy with the model switched off
(zero API spend). Passing --claude enables real model calls and therefore real
spend: it needs --yes-spend as well, and every call is still metered by the
ledger and capped by MAX_SPEND_USD. With --claude the orchestrator plans each
day (PLANNING=0 in the environment switches back to per-decision routing, for
an A/B comparison); --log writes every decision and plan to a JSONL file.
"""

from __future__ import annotations

import argparse
import random

from dotenv import load_dotenv

from gamecore.config import load_config
from gamecore.plan import Planner
from gamecore.telemetry import DecisionLog

from ..agent import WerewolfAgent
from .bots import RandomBot
from .harness import OPPONENTS, run_games


def _ours(config, llm, planner, log, made):
    def make(rng):
        agent = WerewolfAgent(llm=llm, config=config, log=log, say=lambda _msg: None, planner=planner)
        made.append(agent)
        return agent

    return make


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m wolfagent.sim", description=__doc__.splitlines()[0])
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--players", type=int, default=7)
    p.add_argument("--opponents", choices=sorted(OPPONENTS), default="heuristic")
    p.add_argument("--agent", choices=["ours", "random"], default="ours")
    p.add_argument("--self-play", action="store_true")
    p.add_argument("--claude", action="store_true", help="use real Claude calls (spends money)")
    p.add_argument("--yes-spend", action="store_true", help="confirm that --claude may spend API credit")
    p.add_argument("--log", help="write every decision (and plan) to this JSONL file")
    args = p.parse_args(argv)

    load_dotenv()  # before load_config, so .env's MAX_SPEND_USD and model settings apply here too
    config = load_config()
    log = DecisionLog(args.log)
    llm, planner, ledger, made = None, None, None, []
    if args.claude:
        if not args.yes_spend:
            p.error("--claude spends real API credit; add --yes-spend to confirm")
        from ..factory import build_agent

        llm = build_agent(config).llm
        ledger = llm._ledger
        if config.planning:
            planner = Planner(llm, tier=config.planner_tier, log=log, say=lambda _msg: None)
    ours = (lambda rng: RandomBot(random.Random(rng.random()))) if args.agent == "random" else _ours(config, llm, planner, log, made)
    def record(sim, result, seat):
        role = sim.roles[seat]
        won = (result.winner == "wolf") == (role == "wolf")
        log.write(game=sim.game_id, game_type="werewolf", kind="result", outcome="won" if won else "lost",
                  score=1.0 if won else 0.0, role=role, seat=seat, days=result.days, termination=result.reason)

    report = run_games(games=args.games, seed=args.seed, ours=ours, opponent=args.opponents,
                       n_players=args.players, self_play=args.self_play, on_result=record)
    print("\n".join(report.lines()))
    if made:
        totals = {k: sum(a.stats.get(k, 0) for a in made) for k in ("llm", "fallback", "forced", "plan", "usd")}
        decided = totals["llm"] + totals["fallback"] + totals["forced"]
        print(f"decisions={decided} by_model={totals['llm']} fallback={totals['fallback']} forced={totals['forced']} "
              f"plans={totals['plan']} spend_this_run=${totals['usd']:.4f}")
    if ledger is not None:
        s = ledger.summary()
        print(f"ledger (all runs): calls={s['calls']} spend=${s['usd']:.4f} of cap ${config.max_spend_usd:.2f} "
              f"cache_read_share={s['cache_read_share']:.0%} out_tokens={s['output_tokens']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
