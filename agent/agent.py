"""The agent the runtime plays with: a Werewolf agent driven by Claude.

`python -m agent --tournament` / `--match` build one `WerewolfAgent` per game
(see wolfagent/agent.py). Only the games named in ALLOWED_GAMES (default:
werewolf) are ever started; see altruagent/official.py.
"""

from wolfagent.factory import build_agent


def create_agent():
    return build_agent()
