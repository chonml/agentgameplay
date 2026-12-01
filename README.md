# agentgameplay

Werewolf and Pokémon (VGC doubles draft) agents for the UCLA AltruAgent tournament (STAT 414), built on the
[AltruAgent starter kit](docs/starter-README.md). An **orchestrator** (Opus 5.5 or Sonnet 5.5) plans at the
moments that decide a game; a fast **executor** (Haiku 5.5) makes the routine moves with that plan in its
prompt; code handles state parsing, legality, clocks, spend limits and deterministic fallbacks.

## How it plays

```
runtime (altruagent/, vendored starter)     agent/agent.py   one router per match, chosen by game type
  auth, assignments, seat leases, MCP  --->   werewolf                  -> wolfagent/
  state_version / retry / waiting             pokemon_vgc_doubles_draft -> pokeagent/
                                              any other allowed game    -> gamecore/generic.py

gamecore/   config.py  ledger.py (spend ledger + governor)  llm.py (Claude client, cached prompt + plan block)
            plan.py (orchestrator plans)  execute.py (ask, validate, retry once)  telemetry.py (decision log)
            report.py (win rates with confidence intervals, fallbacks, clocks, spend; one game's timeline)
wolfagent/  view, claims, belief (P(wolf) tracker) + worlds.py (exact role enumeration), policy, prompts, sim/
pokeagent/  calc.py (level-50 damage and speed), board.py (observation -> board + damage table),
            search.py (one-turn lookahead vs the opponent's likely replies), prompts, agent
```

**Who decides what**

| Game | Orchestrator | Haiku executor | Fallback (no model) |
|---|---|---|---|
| Werewolf | A plan at the first daytime decision of each day, revised once if a new seer claim appears or this seat is accused by two players. It makes the vote and the talk itself on a **critical day** (one wrong elimination lets the wolves reach parity), and the seer's talk once a living wolf is found. | Night checks and kills, routine votes and chat, following the plan's read, vote target and lines | The plan's target, else the belief tracker's pick; scripted lines |
| Pokémon draft | First pick: ranks the whole pool, sets the archetype, makes the pick (Sonnet: 15 s clock) | Later picks, from the ranking and both rosters | The ranking's first available card |
| Team Preview | Lineup and the battle plan (win condition, threats, what to preserve) | Only if the plan fails | First four of the roster |
| Battle | Replans and plays the turn after a faint, every 4 turns, and every endgame turn (Sonnet, while the 7-minute bank has 150 s+) | Every other turn, with the plan, a board summary, per-target damage / KO estimates and the lookahead's best lines | The lookahead's best line |
| Other games | A plan every 8 decisions | Picks an action id from the legal list | First legal action |

- **Evidence from code, decisions from the models.** Werewolf: P(wolf) blends the heuristic tracker with an
  exact enumeration of every role assignment consistent with the hard facts (revealed roles, a real seer's
  checks are true, a wolf knows every wolf), which catches fake seer claims. Pokémon: a one-turn lookahead plays
  out every pair of our choices against the opponent's likely replies (sets are public from the draft: Protect,
  Fake Out, speed order, Trick Room, redirection, Helping Hand, spread moves) and ranks them by a blend of the
  result against the opponent's equilibrium mix and the worst case. Moves that will fail (Fake Out after the
  first turn, Protect twice in a row) are flagged. The models see this as evidence and still make the call.
- **Never losing to our own errors.** If a game agent raises, the router logs it and plays the starter's
  always-legal smoke move instead of failing the match (a failed match stops the seat, and a stopped Pokémon
  seat forfeits when its bank runs out). Every Werewolf move, plan included, fits a 95 s budget (the server
  idles a decision at 120 s) and a message fits what is left of its discussion window.
- **Budget.** One ledger for all games. At 50% of `MAX_SPEND_USD` the orchestrator steps down from Opus to
  Sonnet, at 75% to Haiku, and at 100% model use stops (fallbacks keep playing). Per-game caps:
  `WOLF_PER_GAME_USD` (0.40) and `POKEMON_PER_GAME_USD` (0.60).
- **Clocks.** Pokémon decisions are budgeted against the server's clock: a draft pick gets 11 s of its 15,
  Team Preview 70 s of 85, a battle turn at most 40 s and never takes the 7-minute bank below 45 s.
- **Safety.** Opponent chat only appears in an `untrusted_chat` field; Werewolf claims are extracted by regex,
  not by a model; wolves cannot vote for or whisper to anyone but allowed targets; public reasons for wolves,
  the seer and every Pokémon draft pick are code-written so they give nothing away. Plans are private.
- **Only allowed games.** `ALLOWED_GAMES` (default `werewolf,pokemon_vgc_doubles_draft`) drops every other
  game's assignments before a worker starts (`altruagent/official.py`); the router refuses them again.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env        # then fill in the two keys; .env is gitignored
```

`.env` needs the Official Agent Key (`ALTRUAGENT_OFFICIAL_AGENT_KEY`, or the alias `AGENT_KEY`) and
`ANTHROPIC_API_KEY`. Use a key from a dedicated Console workspace with a **$50 spend limit**: that is the
hard cap. `MAX_SPEND_USD=45` is the soft cap enforced by the local ledger (`.spend/ledger.sqlite3`); it counts
everything spent since the ledger was created, tests included. `PLANNING=0` turns the orchestrator off
(Werewolf then routes each decision to a tier on its own, as before), `PLANNER_TIER=main` runs it on Sonnet,
and `EXECUTOR_TIER=main` runs routine decisions on Sonnet instead of Haiku.

## Commands

```bash
.venv/bin/python -m pytest -q                         # offline tests, no network, no key
.venv/bin/python -m wolfagent.sim --games 300         # offline Werewolf simulator, model off, $0
.venv/bin/python -m wolfagent.sim --games 3 --claude --yes-spend --log sim.jsonl   # REAL Claude calls (~$0.05/game)
PLANNING=0 .venv/bin/python -m wolfagent.sim --games 21 --seed 11 --claude --yes-spend   # A/B: old routing
.venv/bin/python -m bench --dry-run                   # 17 graded positions, model off: fallbacks + lookahead ($0)
.venv/bin/python -m bench --executor fast,main --yes-spend   # same positions through Claude (~$0.30 per tier)
.venv/bin/python -m gamecore.report                   # win rates (95% CI) by game and role, fallbacks, clocks, spend
.venv/bin/python -m gamecore.report --game <id>       # one game's decisions and plans, to explain a loss
.venv/bin/python -m agent --check-tournament          # key accepted, platform reachable, agent builds ($0)
.venv/bin/python -m agent --match                     # play your Testing games (leave running)
.venv/bin/python -m agent --tournament                # play registered tournament games (leave running)
```

## Before a tournament

1. Raise the Console workspace limit to $50 and set `MAX_SPEND_USD=45` in `.env` (below 50% of the soft cap the
   orchestrator runs on Opus; above it, Sonnet).
2. Play Testing games of each game on the platform (Werewolf: all seven seats "Mine (self-hosted)";
   Pokémon: both seats, or one against a reference bot), then run `python -m gamecore.report`: win rate and
   its interval, fallbacks, `safety_net_errors` and `near_clock` (both should be 0), spend per game. Explain each
   loss with `--game <id>`. Twenty games only pin a win rate down to about +/-20 points.
3. Register on the dashboard for Werewolf and `pokemon_vgc_doubles_draft` entries only. Run one instance, started
   before the connect deadline (4 minutes after a game is created by default), and stop your test run first.

## What is and is not verified

- Offline (967 tests, no network): rules engine, parsing (including the claim phrasings LLM players use),
  belief tracker and exact enumeration, guardrails, ledger and governor, the Claude client with a fake SDK, plan
  points and routing, the Pokémon calculator, board, lookahead, all three Pokémon phases and their clocks, a real
  battle payload from a Testing game (`tests/fixtures/pokemon_live_sample.json`), the router's safety net, the
  result hook, the report, the benchmark positions with the model off, and the starter's suite.
- Decision benchmark (`python -m bench`, 11 Werewolf + 6 Pokémon positions with a clear best move, each run
  twice through Claude): Haiku executor 34/34, Sonnet executor 32/34 (it whispered to its wolf partner a second
  time instead of talking to the table). Both near 100%, so these positions show both are sound, not which is
  stronger on harder ones; Haiku stays the default. With the model off, the fallbacks and lookahead score 17/17.
  The free dry run found and fixed: unparsed claims ("I am the real seer", "checked Player6 on night 1: wolf",
  "Night 2 Player3: wolf"), a scripted seer that did not reveal while being voted out, and a lookahead that
  treated Protect as free.
- Live Testing games, this version: Werewolf as a wolf against six "Reference Strong" bots, won (a fake seer
  counter-claim, the real seer killed, a forced tie on the critical day); 7-seat self-play, village won. Two
  Pokémon self-play games: draft, Team Preview and battle on real payloads with 0 fallbacks, 0 safety-net errors
  and every decision far inside its clock (draft picks 2-6.5 s of 15, Team Preview 17-21 s of 85, turns 3-9 s
  of 50). The real payload showed the server lists all 6 of our roster in `team`; only the 4 brought now count.
- Werewolf, offline simulator against scripted bots ($0): the exact enumeration matched or slightly beat the
  heuristic alone. Live Claude in the simulator, plans + Haiku vs per-decision routing (21 games each): no
  measurable difference in decisions (86% vs 84% of village votes on a wolf), twice the cost; those bots decide
  most games, so this cannot show whether plans help against LLM opponents.
- **Not yet verified:** play against other students' agents; a full Pokémon game where the opponent is not our
  own agent; whether plans beat per-decision routing against LLM opponents.

The course requirement that the LLM meaningfully influence decisions is auditable: every decision is
logged with `source` = `llm` (executor), `plan` (orchestrator), `fallback` or `forced`, and every plan in full.
