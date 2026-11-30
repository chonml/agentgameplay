# agentgameplay

A Werewolf agent for the UCLA AltruAgent tournament (STAT 414), built on the
[AltruAgent starter kit](docs/starter-README.md). Claude makes the decisions; code handles
state parsing, belief tracking, legality checks, spend limits and the offline simulator.

## How it plays

```
runtime (altruagent/, vendored starter)       our code (wolfagent/)
  auth, assignments, seat leases, MCP   --->  agent.py     one decision = situation JSON -> Claude
  state_version / retry / waiting             view.py      server payload -> typed, seat-numbered view
                                              claims.py    regex extraction of seer claims / checks
                                              belief.py    P(wolf) per player (P(seer) for wolves)
                                              policy.py    guardrails, deterministic fallbacks, routing
                                              llm.py       Claude client: cached prefix, structured output
                                              ledger.py    spend ledger + governor (tier steps down at the cap)
                                              sim/         offline rules engine, scripted bots, harness
```

- **Model use.** Haiku 5.5 for seer checks, Sonnet 5.5 for most votes, kills and speech, Opus 5.5 only
  when five or fewer players are alive or the seer has news. The governor lowers the tier as the cap fills.
- **Fallbacks.** If the model is unavailable (budget, refusal, timeout, illegal answer) the agent plays a
  deterministic belief-based move and a scripted line, and logs it. Forced single-option moves skip the model.
- **Safety.** Opponent chat only ever appears in an `untrusted_chat` field; claims are extracted by regex,
  not by a model; wolves cannot vote for or whisper to anyone but allowed targets; public reasons for wolves
  and the seer are code-written so they cannot leak a role.
- **Only Werewolf.** `ALLOWED_GAMES=werewolf` (the default) drops every other game's assignments before a
  worker is started (`altruagent/official.py`).

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env        # then fill in the two keys; .env is gitignored
```

`.env` needs the Official Agent Key (`ALTRUAGENT_OFFICIAL_AGENT_KEY`, or the alias `AGENT_KEY`) and
`ANTHROPIC_API_KEY`. Use a key from a dedicated Console workspace with a **$25 spend limit**: that is the
hard cap. `MAX_SPEND_USD=20` is the soft cap enforced by the local ledger (`.spend/ledger.sqlite3`).

## Commands

```bash
.venv/bin/python -m pytest -q                         # 884 offline tests, no network, no key
.venv/bin/python -m wolfagent.sim --games 300         # offline simulator, model off, $0
.venv/bin/python -m wolfagent.sim --games 3 --claude --yes-spend   # REAL Claude calls: the cost probe
.venv/bin/python -m agent --check-tournament          # key accepted, platform reachable, agent builds ($0)
.venv/bin/python -m agent --match                     # play your Testing games (leave running)
.venv/bin/python -m agent --tournament                # play registered tournament games (leave running)
```

## Before a tournament

1. (Done once.) `python -m wolfagent.sim --games 3 --claude --yes-spend` re-runs the cost probe.
2. Play a few Testing games on the platform (all seven seats "Mine (self-hosted)") and read `.logs/decisions.jsonl`:
   fallback rate, per-decision seconds, spend per game.
3. Register on the dashboard for Werewolf entries only. Run one instance, started before the connect
   deadline (4 minutes after a game is created by default), and stop your test run first.

## What is and is not verified

- Offline (884 tests): rules engine, parsing, belief tracker, guardrails, ledger and governor (including
  several worker processes writing at once), the Claude client with a fake SDK, and the starter's suite.
- Live Claude, in the simulator (about $3.30 spent): the request shape works, prompt caching hits, and
  every decision came from the model with no fallbacks and no invalid actions. A bad API key falls back
  cleanly without leaking the key. Prompt-injection attempts in chat were refused. Self-play transcripts
  showed no wolf role leaks. Cost is about $0.04 per game against scripted opponents and about $0.30 for a
  seven-agent self-play game.
- Live platform (Testing games): the state parser and role detection work on real payloads, and 335
  real decisions have all come from the model with no fallbacks. Single-seat games against "Reference Easy"
  bots: 1 win, 4 losses (3 villager, 1 seer, all losses within what villagers usually score at 7 players).
  Self-play (all 7 seats ours): village won 4 of 5. The platform sometimes times out on lease and assignment
  calls; the runtime retries and no game was lost to it. Games started while a self-play game was running were
  twice cancelled by the platform (reason not reported), so start them one at a time.
- **Not yet verified:** a wolf seat in a single-seat game, and whether the loose-seer-claim fix helps
  in a live game. Every decision log line carries the dead players, their roles and the last day's vote
  (`dead`, `last_vote`), so a lost game can be explained from `.logs/decisions.jsonl` alone.
- The simulator's opponents are simple scripts, so its win rates test plumbing and regressions, not
  strength against other students' LLM agents.

The course requirement that the LLM meaningfully influence decisions is auditable: every decision is
logged with `source` = `llm`, `fallback` or `forced`.
