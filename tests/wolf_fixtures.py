"""Shared builders for the wolfagent tests: server-shaped Werewolf payloads and fake collaborators."""

from __future__ import annotations

from altruagent import DecisionContext, GameState

N = 7
NAMES = [f"Agent{i}" for i in range(N)]
PLAYERS = [{"position": i, "name": NAMES[i], "agent_id": f"a{i}"} for i in range(N)]


def raw_state(*, me=2, role="villager", allies=(), checks=None, day=2, sub_phase="day_vote", alive=None,
              dead=(), history=(), actions=(), messages=(), phase="moving", seconds=None, eliminated=False):
    """A ``get_game_state`` payload. ``actions`` is [(action_id, label)], ``dead`` [(day, seat, role, cause)]."""
    alive = list(range(N)) if alive is None else list(alive)
    lines = ["=== Werewolf ===", f"Your role: {role.upper()}"]
    if allies:
        lines.append("Your fellow wolves: " + ", ".join(f"Player{a}" for a in allies))
    if checks:
        lines.append("Your investigations: " + ", ".join(f"Player{s} is {'wolf' if w else 'villager'}" for s, w in checks.items()))
    lines.append(f"Day {day} | phase {sub_phase} | alive {len(alive)}/{N}")
    raw = {
        "session_id": "g1", "game_type": "werewolf", "status": "in_progress", "state_version": 5, "phase": phase,
        "observation": "\n".join(lines), "is_terminal": False, "is_current_actor": bool(actions),
        "your_position": me, "players": PLAYERS, "eliminated": eliminated, "messaging_enabled": True,
        "messaging_seconds_left": seconds, "terminated_messaging": [],
        "new_messages": [{"seq": m[0], "sender": m[1], "recipients": list(m[3]) if len(m) > 3 else [], "content": m[2], "type": "chat"} for m in messages],
        "game_state": {
            "day": day, "phase": sub_phase, "winner": None, "alive": [NAMES[s] for s in alive],
            "dead": [{"day": d, "player": NAMES[s], "role": r, "cause": c} for d, s, r, c in dead],
            "vote_history": [
                {"day": d, "votes": {NAMES[v]: ("abstain" if t is None else NAMES[t]) for v, t in votes.items()},
                 "eliminated": None if e is None else NAMES[e]}
                for d, votes, e in history
            ],
        },
    }
    if actions:
        raw["legal_actions"] = {"session_id": "g1", "state_version": 5, "actions": [
            {"action_id": a, "label": l, "input": {"session_id": "g1", "action_id": a, "state_version": 5}} for a, l in actions]}
    return raw


def state(**kwargs) -> GameState:
    return GameState.from_mcp_state(raw_state(**kwargs))


def vote_actions(me, alive=None, abstain=True):
    alive = list(range(N)) if alive is None else list(alive)
    acts = [(str(s), f"Vote to eliminate Player{s}") for s in alive if s != me]
    if abstain:
        acts.append((str(N), "Abstain"))
    return acts


def ctx(seat=2, game="werewolf"):
    return DecisionContext(session_id="g1", tournament_id=None, game_type=game, agent_id=f"a{seat}", seat_position=seat)
