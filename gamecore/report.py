"""``python -m gamecore.report``: how the agents are doing, from the decision log.

    python -m gamecore.report                        # .logs/decisions.jsonl (WOLF_LOG_PATH)
    python -m gamecore.report --log sim.jsonl        # a simulator run (wolfagent.sim --log)
    python -m gamecore.report --game <session_id>    # one game's timeline, to explain a loss

The summary gives, per game type (and per Werewolf role): games, wins, the win
rate with its 95% confidence interval (Wilson), spend per game, how decisions
were made (orchestrator plan, executor, fallback, forced), safety-net errors,
and decisions that came close to a clock. Only games with a ``result`` line
count towards the win rate; those lines exist from this version on.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv

from .config import load_config

# Seconds after which a decision is near its clock (the platform plays a random move at 50 s for a
# Pokémon turn, 15 s for a draft pick, 85 s at Team Preview; Werewolf idles a decision out at 120 s).
NEAR_CLOCK = {"draft_pick": 12.0, "select_lineup": 75.0, "doubles_turn": 38.0}
NEAR_CLOCK_DEFAULT = 90.0
WON = {"won"}
COUNTED = {"won", "lost", "drew", "resigned", "timed out"}


def wilson(wins: int, games: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a win rate."""
    if games == 0:
        return 0.0, 1.0
    p = wins / games
    denom = 1 + z * z / games
    centre = (p + z * z / (2 * games)) / denom
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def read(path: Path) -> list[dict]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        if isinstance(line, dict):
            lines.append(line)
    return lines


def _game_types(lines: list[dict]) -> dict[str, str]:
    types: dict[str, str] = {}
    for line in lines:
        game = line.get("game")
        if game and line.get("game_type"):
            types.setdefault(game, line["game_type"])
    return types


def summary(lines: list[dict]) -> list[str]:
    types = _game_types(lines)
    games: dict[str, list[dict]] = defaultdict(list)
    for line in lines:
        if line.get("game"):
            games[line["game"]].append(line)

    results = defaultdict(lambda: Counter())  # (game type, role) -> outcomes
    spend: dict[str, list[float]] = defaultdict(list)
    sources: dict[str, Counter] = defaultdict(Counter)
    near: dict[str, int] = Counter()
    errors: dict[str, int] = Counter()
    for game, entries in games.items():
        game_type = types.get(game, "werewolf")
        spend[game_type].append(sum(float(e.get("usd") or 0) for e in entries if e.get("kind") != "result"))
        for entry in entries:
            kind = entry.get("kind") or ""
            if kind == "result":
                outcome = entry.get("outcome") or "no result"
                results[(game_type, None)][outcome] += 1
                if entry.get("role"):
                    results[(game_type, entry["role"])][outcome] += 1
            elif kind == "error":
                errors[game_type] += 1
            elif not kind.startswith("plan"):
                source = entry.get("source") or "?"
                sources[game_type]["orchestrator" if source == "plan" else source] += 1
                if float(entry.get("seconds") or 0) > NEAR_CLOCK.get(kind, NEAR_CLOCK_DEFAULT):
                    near[game_type] += 1
            else:
                sources[game_type]["plan" if entry.get("source") == "plan" else "plan_failed"] += 1

    out = []
    for game_type in sorted(set(types.values()) | set(spend)):
        out.append(f"{game_type}")
        for (kind, role), outcomes in sorted(results.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
            if kind != game_type:
                continue
            played = sum(n for outcome, n in outcomes.items() if outcome in COUNTED)
            wins = sum(outcomes[o] for o in WON)
            low, high = wilson(wins, played)
            rate = f"{wins / played:.0%}" if played else "-"
            label = f"  {role or 'all':<9}"
            extra = ", ".join(f"{o}={n}" for o, n in sorted(outcomes.items()) if o not in COUNTED)
            out.append(f"{label} games={played:<4} wins={wins:<4} win_rate={rate:<4} 95%CI=[{low:.0%}, {high:.0%}]"
                       + (f"  ({extra})" if extra else ""))
        if not any(kind == game_type for kind, _ in results):
            out.append("  no result lines yet (games played before results were logged)")
        made = sources[game_type]
        decided = sum(n for s, n in made.items() if not s.startswith("plan"))
        fallback = made.get("fallback", 0)
        per_game = spend[game_type]
        out.append(f"  decisions={decided} executor={made.get('llm', 0)} orchestrator={made.get('orchestrator', 0)} "
                   f"fallback={fallback} ({fallback / max(decided, 1):.1%}) forced={made.get('forced', 0)} | "
                   f"plans={made.get('plan', 0)} plans_failed={made.get('plan_failed', 0)} | "
                   f"safety_net_errors={errors[game_type]} near_clock={near[game_type]}")
        if per_game:
            out.append(f"  spend: ${sum(per_game):.2f} over {len(per_game)} game(s), ${sum(per_game) / len(per_game):.3f}/game, "
                       f"max ${max(per_game):.3f}")
    return out or ["no decisions in this log"]


def timeline(lines: list[dict], game: str) -> list[str]:
    out = []
    for entry in (e for e in lines if e.get("game") == game):
        kind, source = entry.get("kind"), entry.get("source")
        head = f"{kind:<14} {source or '':<8} {entry.get('tier') or '':<6} {entry.get('seconds', ''):>6}s"
        where = " ".join(f"{k}={entry[k]}" for k in ("day", "turn", "pick", "role") if entry.get(k) is not None)
        if kind and kind.startswith("plan"):
            plan = entry.get("plan") or {}
            body = f"objective: {plan.get('objective', '')} | rules: {'; '.join(plan.get('rules') or [])[:300]}"
            if entry.get("detail"):
                body = f"FAILED: {entry['detail']}"
        elif kind == "result":
            body = f"OUTCOME {entry.get('outcome')} score={entry.get('score')} stats={entry.get('stats')}"
        elif kind == "message":
            body = f"{entry.get('chosen')}: {entry.get('text') or ''}" + (f" (to {entry['to']})" if entry.get("to") else "")
        else:
            body = f"chose {json.dumps(entry.get('chosen'))}" + (f" | {entry['reason']}" if entry.get("reason") else "")
            if entry.get("last_vote"):
                body += f" | last vote {entry['last_vote']}"
        detail = f" [{entry['detail']}]" if entry.get("detail") and not (kind or "").startswith("plan") else ""
        out.append(f"{head} {where:<16} {body}{detail}")
    return out or [f"no lines for game {game!r}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gamecore.report", description=__doc__.splitlines()[0])
    parser.add_argument("--log", help="decision log (default: WOLF_LOG_PATH or .logs/decisions.jsonl)")
    parser.add_argument("--game", help="print one game's timeline")
    args = parser.parse_args(argv)
    load_dotenv()  # WOLF_LOG_PATH may be set in .env
    path = Path(args.log) if args.log else load_config().log_path
    if not path.exists():
        print(f"no decision log at {path}")
        return 1
    lines = read(path)
    print("\n".join(timeline(lines, args.game) if args.game else summary(lines)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
