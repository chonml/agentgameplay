"""One-turn lookahead for VGC doubles: our joint moves scored against the opponent's likely replies.

For every pair of our slot choices and every pair of the opponent's plausible replies,
the turn is played out by a small resolver: switches first, then priority and speed
order (reversed under Trick Room), Protect, Fake Out flinches, Follow Me / Rage Powder
redirection, Helping Hand, spread moves, retargeting when a target has fainted, and
average damage from ``calc.py``. A turn is worth the HP fraction we take off them minus
what we lose, plus one Pokémon's worth for each KO either way, plus small fixed bonuses
for setting Tailwind / Trick Room or putting a target to sleep, and a small price on each
Protect (the resolver cannot see past this turn, so those moves would otherwise look worth
nothing, or in Protect's case free).

The opponent's options come from its sets, which are public from the draft: Protect,
Fake Out on its first turn out, and its strongest damaging moves (names looked up in
``MOVES``; an unknown move set falls back to a STAB attack of each of its types). The
game is simultaneous, so the answer is a mix, not a single move: fictitious play finds
the opponent's equilibrium mix, and each of our joint moves is ranked by a blend of its
value against that mix and its worst case. Everything is approximate, and the prompt
says so: it is evidence for the executor, and the fallback move when there is no model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .board import Board
from .calc import Battler, Move, damage_range, ident, speed

# id -> (type, category, base power, priority, target): target is "single", "foes" (both foes) or "all" (ally too)
MOVES: dict[str, tuple[str, str, int, int, str]] = {
    "moonblast": ("fairy", "special", 95, 0, "single"), "dazzlinggleam": ("fairy", "special", 80, 0, "foes"),
    "shadowball": ("ghost", "special", 80, 0, "single"), "psychic": ("psychic", "special", 90, 0, "single"),
    "psyshock": ("psychic", "special", 80, 0, "single"), "expandingforce": ("psychic", "special", 80, 0, "single"),
    "hypervoice": ("normal", "special", 90, 0, "foes"), "boomburst": ("normal", "special", 140, 0, "all"),
    "heatwave": ("fire", "special", 95, 0, "foes"), "overheat": ("fire", "special", 130, 0, "single"),
    "flamethrower": ("fire", "special", 90, 0, "single"), "eruption": ("fire", "special", 150, 0, "foes"),
    "waterspout": ("water", "special", 150, 0, "foes"), "muddywater": ("water", "special", 90, 0, "foes"),
    "surf": ("water", "special", 90, 0, "all"), "hydropump": ("water", "special", 110, 0, "single"),
    "scald": ("water", "special", 80, 0, "single"), "thunderbolt": ("electric", "special", 90, 0, "single"),
    "thunder": ("electric", "special", 110, 0, "single"), "discharge": ("electric", "special", 80, 0, "all"),
    "electroweb": ("electric", "special", 55, 0, "foes"), "voltswitch": ("electric", "special", 70, 0, "single"),
    "risingvoltage": ("electric", "special", 70, 0, "single"), "dracometeor": ("dragon", "special", 130, 0, "single"),
    "dragonpulse": ("dragon", "special", 85, 0, "single"), "energyball": ("grass", "special", 90, 0, "single"),
    "gigadrain": ("grass", "special", 75, 0, "single"), "leafstorm": ("grass", "special", 130, 0, "single"),
    "icebeam": ("ice", "special", 90, 0, "single"), "blizzard": ("ice", "special", 110, 0, "foes"),
    "icywind": ("ice", "special", 55, 0, "foes"), "sludgebomb": ("poison", "special", 90, 0, "single"),
    "sludgewave": ("poison", "special", 95, 0, "all"), "earthpower": ("ground", "special", 90, 0, "single"),
    "focusblast": ("fighting", "special", 120, 0, "single"), "aurasphere": ("fighting", "special", 80, 0, "single"),
    "vacuumwave": ("fighting", "special", 40, 1, "single"), "darkpulse": ("dark", "special", 80, 0, "single"),
    "snarl": ("dark", "special", 55, 0, "foes"), "flashcannon": ("steel", "special", 80, 0, "single"),
    "makeitrain": ("steel", "special", 120, 0, "foes"), "powergem": ("rock", "special", 80, 0, "single"),
    "hurricane": ("flying", "special", 110, 0, "single"), "airslash": ("flying", "special", 75, 0, "single"),
    "bleakwindstorm": ("flying", "special", 100, 0, "foes"), "sandsearstorm": ("ground", "special", 100, 0, "foes"),
    "wildboltstorm": ("electric", "special", 100, 0, "foes"), "springtidestorm": ("fairy", "special", 100, 0, "foes"),
    "astralbarrage": ("ghost", "special", 120, 0, "foes"), "dragonenergy": ("dragon", "special", 150, 0, "foes"),
    "fleurcannon": ("fairy", "special", 130, 0, "single"), "matchagotcha": ("grass", "special", 80, 0, "foes"),
    "electrodrift": ("electric", "special", 100, 0, "single"), "terablast": ("normal", "special", 80, 0, "single"),
    "bloodmoon": ("normal", "special", 140, 0, "single"), "torchsong": ("fire", "special", 80, 0, "single"),
    "hydrosteam": ("water", "special", 80, 0, "single"), "pollenpuff": ("bug", "special", 90, 0, "single"),
    "bugbuzz": ("bug", "special", 90, 0, "single"), "strugglebug": ("bug", "special", 50, 0, "foes"),
    "drainingkiss": ("fairy", "special", 50, 0, "single"), "mysticalfire": ("fire", "special", 75, 0, "single"),
    "armorcannon": ("fire", "special", 120, 0, "single"), "tachyoncutter": ("steel", "special", 50, 0, "single"),
    "weatherball": ("normal", "special", 50, 0, "single"), "psychicnoise": ("psychic", "special", 75, 0, "single"),
    "glaciallance": ("ice", "physical", 120, 0, "foes"), "precipiceblades": ("ground", "physical", 120, 0, "foes"),
    "headlongrush": ("ground", "physical", 120, 0, "single"), "earthquake": ("ground", "physical", 100, 0, "all"),
    "highhorsepower": ("ground", "physical", 95, 0, "single"), "stompingtantrum": ("ground", "physical", 75, 0, "single"),
    "bulldoze": ("ground", "physical", 60, 0, "all"), "rockslide": ("rock", "physical", 75, 0, "foes"),
    "stoneedge": ("rock", "physical", 100, 0, "single"), "closecombat": ("fighting", "physical", 120, 0, "single"),
    "drainpunch": ("fighting", "physical", 75, 0, "single"), "sacredsword": ("fighting", "physical", 90, 0, "single"),
    "lowkick": ("fighting", "physical", 60, 0, "single"), "superpower": ("fighting", "physical", 120, 0, "single"),
    "collisioncourse": ("fighting", "physical", 100, 0, "single"), "machpunch": ("fighting", "physical", 40, 1, "single"),
    "flareblitz": ("fire", "physical", 120, 0, "single"), "firepunch": ("fire", "physical", 75, 0, "single"),
    "bitterblade": ("fire", "physical", 90, 0, "single"), "temperflare": ("fire", "physical", 75, 0, "single"),
    "heatcrash": ("fire", "physical", 80, 0, "single"), "waterfall": ("water", "physical", 80, 0, "single"),
    "liquidation": ("water", "physical", 85, 0, "single"), "wavecrash": ("water", "physical", 120, 0, "single"),
    "aquajet": ("water", "physical", 40, 1, "single"), "jetpunch": ("water", "physical", 60, 1, "single"),
    "flipturn": ("water", "physical", 60, 0, "single"), "surgingstrikes": ("water", "physical", 25, 0, "single"),
    "woodhammer": ("grass", "physical", 120, 0, "single"), "grassyglide": ("grass", "physical", 55, 0, "single"),
    "hornleech": ("grass", "physical", 75, 0, "single"), "ivycudgel": ("grass", "physical", 100, 0, "single"),
    "powerwhip": ("grass", "physical", 120, 0, "single"), "seedbomb": ("grass", "physical", 80, 0, "single"),
    "flowertrick": ("grass", "physical", 70, 0, "single"), "iciclecrash": ("ice", "physical", 85, 0, "single"),
    "icespinner": ("ice", "physical", 80, 0, "single"), "iciclespear": ("ice", "physical", 25, 0, "single"),
    "tripleaxel": ("ice", "physical", 20, 0, "single"), "icepunch": ("ice", "physical", 75, 0, "single"),
    "knockoff": ("dark", "physical", 65, 0, "single"), "suckerpunch": ("dark", "physical", 70, 1, "single"),
    "kowtowcleave": ("dark", "physical", 85, 0, "single"), "crunch": ("dark", "physical", 80, 0, "single"),
    "wickedblow": ("dark", "physical", 75, 0, "single"), "throatchop": ("dark", "physical", 80, 0, "single"),
    "lashout": ("dark", "physical", 75, 0, "single"), "ironhead": ("steel", "physical", 80, 0, "single"),
    "heavyslam": ("steel", "physical", 80, 0, "single"), "gigatonhammer": ("steel", "physical", 160, 0, "single"),
    "behemothblade": ("steel", "physical", 100, 0, "single"), "bulletpunch": ("steel", "physical", 40, 1, "single"),
    "playrough": ("fairy", "physical", 90, 0, "single"), "spiritbreak": ("fairy", "physical", 75, 0, "single"),
    "poltergeist": ("ghost", "physical", 110, 0, "single"), "shadowsneak": ("ghost", "physical", 40, 1, "single"),
    "ragefist": ("ghost", "physical", 75, 0, "single"), "lastrespects": ("ghost", "physical", 50, 0, "single"),
    "dragonclaw": ("dragon", "physical", 80, 0, "single"), "outrage": ("dragon", "physical", 120, 0, "single"),
    "scaleshot": ("dragon", "physical", 25, 0, "single"), "dragondarts": ("dragon", "physical", 50, 0, "single"),
    "dragonascent": ("flying", "physical", 120, 0, "single"), "bravebird": ("flying", "physical", 120, 0, "single"),
    "acrobatics": ("flying", "physical", 55, 0, "single"), "dualwingbeat": ("flying", "physical", 40, 0, "single"),
    "extremespeed": ("normal", "physical", 80, 2, "single"), "facade": ("normal", "physical", 70, 0, "single"),
    "doubleedge": ("normal", "physical", 120, 0, "single"), "bodyslam": ("normal", "physical", 85, 0, "single"),
    "populationbomb": ("normal", "physical", 20, 0, "single"), "ragingbull": ("normal", "physical", 90, 0, "single"),
    "fakeout": ("normal", "physical", 40, 3, "single"), "uturn": ("bug", "physical", 70, 0, "single"),
    "leechlife": ("bug", "physical", 80, 0, "single"), "firstimpression": ("bug", "physical", 90, 2, "single"),
    "lunge": ("bug", "physical", 80, 0, "single"), "gunkshot": ("poison", "physical", 120, 0, "single"),
    "poisonjab": ("poison", "physical", 80, 0, "single"), "wildcharge": ("electric", "physical", 90, 0, "single"),
    "thunderpunch": ("electric", "physical", 75, 0, "single"), "supercellslam": ("electric", "physical", 100, 0, "single"),
    "zenheadbutt": ("psychic", "physical", 80, 0, "single"), "psychicfangs": ("psychic", "physical", 85, 0, "single"),
    "psyblade": ("psychic", "physical", 80, 0, "single"),
}
PROTECT = frozenset({"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap",
                     "burningbulwark", "obstruct", "maxguard"})
REDIRECT = frozenset({"followme", "ragepowder", "spotlight"})
SLEEP = frozenset({"spore", "sleeppowder", "hypnosis", "yawn"})
STATUS_PRIORITY = {"helpinghand": 5, "followme": 2, "ragepowder": 2, "tailwind": 0, "trickroom": -7}
PRANKSTER_STATUS = 1
KO_VALUE = 1.0
SETUP_VALUE = 0.35  # Tailwind or Trick Room set this turn, when it helps us
SLEEP_VALUE = 0.3
# A Protect spends a turn: one turn ahead it looks free (nothing happens), so without a price the
# search would Protect whenever the opponent has any threat. Charged to whichever side protects.
PROTECT_COST = 0.15
WORST_WEIGHT = 0.4  # rank = 0.6 * value against their mix + 0.4 * worst case
FICTITIOUS_ROUNDS = 150
THEIR_DAMAGING_PER_FOE = 3


@dataclass(frozen=True)
class Act:
    side: str  # "us" | "them"
    slot: int  # our slot, or their position (0 = target 1, 1 = target 2)
    kind: str  # "move" | "protect" | "redirect" | "helpinghand" | "status" | "switch" | "pass"
    label: str
    move: Move | None = None
    priority: int = 0
    target: tuple[str, int] | None = None  # single-target moves only
    species: str | None = None  # the Pokémon switched in
    option: int | None = None  # our template option index
    template_target: int | None = None  # our template target value


@dataclass
class Line:
    answer: dict  # {"slot_0": {"option", "target"}, "slot_1": {...}}: what choice.build takes
    describe: str
    expected: float
    worst: float
    worst_reply: str

    @property
    def rank(self) -> float:
        return (1 - WORST_WEIGHT) * self.expected + WORST_WEIGHT * self.worst


@dataclass
class Lookahead:
    lines: list[Line]  # best first
    their_mix: list[tuple[str, float]] = field(default_factory=list)  # the replies they play most

    def prompt(self, top: int = 3) -> dict:
        return {
            "note": ("one-turn search by code: value = their HP lost minus ours (1.0 = a full Pokémon), plus 1 per KO "
                     "either way; 'expected' is against the opponent's equilibrium mix, 'worst' against its best reply "
                     "to this exact choice; small bonuses for Tailwind / Trick Room / sleep, a small price on Protect; "
                     "no plans beyond this turn"),
            "best": [{"choice": line.answer, "is": line.describe, "expected": round(line.expected, 2),
                      "worst": round(line.worst, 2), "worst_reply": line.worst_reply} for line in self.lines[:top]],
            "their_likely_replies": [f"{label} ({share:.0%})" for label, share in self.their_mix[:3]],
        }


def lookahead(board: Board, slots: list[dict], *, fails: set[tuple[int, int]] | None = None,
              foe_first_turn: tuple[bool, bool] = (False, False)) -> Lookahead | None:
    """Rank our joint choices. ``fails`` holds (slot, option index) pairs known to fail this turn."""
    ours = [_our_acts(board, n, slot, fails or set()) for n, slot in enumerate(slots)]
    if not ours[0] or not ours[1]:
        return None
    joint = [(a, b) for a in ours[0] for b in ours[1]
             if not (a.kind == b.kind == "switch" and a.species == b.species)]
    theirs = [_their_acts(board, n, foe_first_turn[n]) for n in range(2)]
    replies = [(a, b) for a in theirs[0] for b in theirs[1]]
    if not joint:
        return None
    field_ = _Field(board)
    payoff = [[_resolve(field_, mine, reply) for reply in replies] for mine in joint]
    mix = _their_equilibrium(payoff)
    lines = []
    for i, mine in enumerate(joint):
        row = payoff[i]
        worst_j = min(range(len(row)), key=row.__getitem__)
        lines.append(Line(
            answer={f"slot_{a.slot}": {"option": a.option, "target": a.template_target} for a in mine},
            describe=" + ".join(a.label for a in mine), expected=sum(p * v for p, v in zip(mix, row)),
            worst=row[worst_j], worst_reply=" + ".join(r.label for r in replies[worst_j]),
        ))
    lines.sort(key=lambda line: line.rank, reverse=True)
    their_mix = sorted(((" + ".join(r.label for r in replies[j]), p) for j, p in enumerate(mix) if p > 0.01),
                       key=lambda item: item[1], reverse=True)
    return Lookahead(lines=lines, their_mix=their_mix)


# -- options --------------------------------------------------------------------------------


def _our_acts(board: Board, number: int, slot: dict, fails: set[tuple[int, int]]) -> list[Act]:
    acts: list[Act] = []
    active = board.battler(board.ours[number])
    name = active.species if active else "?"
    for index, option in enumerate(slot.get("options") or []):
        kind = option.get("type")
        if kind == "pass":
            acts.append(Act("us", number, "pass", f"{name} passes", option=index))
            continue
        if kind == "switch":
            species = ident(option.get("species"))
            acts.append(Act("us", number, "switch", f"{name} switches to {species}", species=species, option=index))
            continue
        if kind != "move" or (number, index) in fails or active is None:
            continue
        move_id = ident(option.get("move_id"))
        targets = [t for t in (option.get("targets") or []) if isinstance(t, int) and not isinstance(t, bool)]
        default = targets[0] if targets else None
        if move_id in PROTECT:
            acts.append(Act("us", number, "protect", f"{name} {move_id}", priority=4, option=index, template_target=default))
            continue
        move = board.move_of(number, option)
        priority = MOVES.get(move_id, ("", "", 0, 0, ""))[3]
        if move_id == "grassyglide" and "grassyterrain" in board.fields:
            priority = 1
        if move.category not in ("physical", "special") or move.base_power <= 0:
            status_kind = "redirect" if move_id in REDIRECT else "helpinghand" if move_id == "helpinghand" else "status"
            status_priority = STATUS_PRIORITY.get(move_id, 0) + (PRANKSTER_STATUS if active.ability == "prankster" else 0)
            foe_target = next((t for t in targets if t > 0), default)
            acts.append(Act("us", number, status_kind, f"{name} {move_id}" + (f" -> {_name(board, foe_target)}" if move_id in SLEEP and foe_target else ""),
                            move=move, priority=status_priority, option=index, template_target=foe_target,
                            target=_key(foe_target)))
            continue
        if move.spread or not targets or targets == [0]:
            acts.append(Act("us", number, "move", f"{name} {move_id}", move=move, priority=priority, option=index,
                            template_target=0 if 0 in targets else default))
            continue
        for target in targets:
            if target < 0 and len(targets) > 1:
                continue  # attacking our own side is never in the search's interest
            acts.append(Act("us", number, "move", f"{name} {move_id} -> {_name(board, target)}", move=move,
                            priority=priority, option=index, template_target=target, target=_key(target)))
    return acts


def _their_acts(board: Board, position: int, first_turn: bool) -> list[Act]:
    foe = board.battler(board.theirs[position])
    if foe is None:
        return [Act("them", position, "pass", "(empty)")]
    known = [ident(m) for m in board.sets.get(foe.species).get("moves") or []]
    if not known and board.theirs[position]:
        known = [ident(m) for m in board.theirs[position].get("moves") or []]
    acts: list[Act] = []
    if any(m in PROTECT for m in known):
        acts.append(Act("them", position, "protect", f"{foe.species} protect", priority=4))
    damaging: list[tuple[float, Act]] = []
    moves = [m for m in known if m in MOVES] or [f"stab:{t}" for t in foe.types]
    for move_id in moves:
        if move_id.startswith("stab:"):
            kind_type = move_id[5:]
            category = "physical" if foe.stats.get("atk", 0) >= foe.stats.get("spa", 0) else "special"
            move, priority, reach = Move(move_id, kind_type, category, 85), 0, "single"
        else:
            move_type, category, power, priority, reach = MOVES[move_id]
            move = Move(move_id, move_type, category, power, spread=reach != "single", hits_ally=reach == "all")
        if move_id == "fakeout" and not first_turn:
            continue
        if reach != "single":
            value = sum(_avg(board, foe, board.battler(s), move) for s in board.ours if s)
            damaging.append((value, Act("them", position, "move", f"{foe.species} {move_id}", move=move, priority=priority)))
            continue
        for slot, summary in enumerate(board.ours):
            target = board.battler(summary)
            if target is None:
                continue
            value = _avg(board, foe, target, move) + (0.5 if move_id == "fakeout" else 0.0)
            damaging.append((value, Act("them", position, "move", f"{foe.species} {move_id} -> {target.species}",
                                        move=move, priority=priority, target=("us", slot))))
    damaging.sort(key=lambda item: item[0], reverse=True)
    acts.extend(act for _, act in damaging[:THEIR_DAMAGING_PER_FOE])
    return acts or [Act("them", position, "pass", f"{foe.species} (no known attack)")]


def _key(target: int | None) -> tuple[str, int] | None:
    if not isinstance(target, int) or target == 0:
        return None
    return ("them", target - 1) if target > 0 else ("us", -target - 1)


def _name(board: Board, target: int | None) -> str:
    key = _key(target)
    if key is None:
        return "field"
    summary = (board.theirs if key[0] == "them" else board.ours)[key[1]]
    return ident((summary or {}).get("species")) or "?"


def _avg(board: Board, attacker: Battler | None, defender: Battler | None, move: Move) -> float:
    if attacker is None or defender is None:
        return 0.0
    low, high = damage_range(attacker, defender, move, weather=board.weather)
    return (low + high) / 2


# -- resolving one turn ---------------------------------------------------------------------------


class _Field:
    """The board's Pokémon built once, with cached damage and speed, for thousands of resolved turns."""

    def __init__(self, board: Board) -> None:
        self.board = board
        self.active: dict[tuple[str, int], Battler | None] = {}
        for n in range(2):
            self.active[("us", n)] = board.battler(board.ours[n])
            self.active[("them", n)] = board.battler(board.theirs[n])
        self.bench = {}
        for summary in board.our_team:
            battler = board.battler(summary)
            if battler is not None:
                self.bench[battler.species] = battler
        self.tailwind = {"us": "tailwind" in board.our_side, "them": "tailwind" in board.their_side}
        self._damage: dict[tuple, float] = {}
        self._speed: dict[tuple[str, str], int] = {}

    def damage(self, side: str, attacker: Battler, defender: Battler, move: Move) -> float:
        key = (side, attacker.species, move, defender.species)
        if key not in self._damage:
            self._damage[key] = _avg(self.board, attacker, defender, move)
        return self._damage[key]

    def speed(self, side: str, mon: Battler) -> int:
        key = (side, mon.species)
        if key not in self._speed:
            self._speed[key] = speed(mon, tailwind=self.tailwind[side])
        return self._speed[key]


def _resolve(field_: _Field, ours: tuple[Act, Act], theirs: tuple[Act, Act]) -> float:
    board = field_.board
    mons = dict(field_.active)
    hp: dict[tuple[str, str], float] = {}
    for (side, _), mon in mons.items():
        if mon is not None:
            hp[(side, mon.species)] = mon.hp_fraction
    for act in ours:  # switches happen before any move
        if act.kind == "switch" and act.species in field_.bench:
            incoming = field_.bench[act.species]
            mons[("us", act.slot)] = incoming
            hp.setdefault(("us", incoming.species), incoming.hp_fraction)
    start = dict(hp)
    trick_room = board.trick_room

    def order_key(act: Act) -> tuple[float, float]:
        mon = mons.get((act.side, act.slot))
        pace = field_.speed(act.side, mon) if mon else 0
        return (-act.priority, pace if trick_room else -pace)

    protected: set[tuple[str, int]] = set()
    flinched: set[tuple[str, int]] = set()
    redirect: dict[str, tuple[str, int]] = {}  # side -> the slot that draws single-target moves aimed at that side
    helped: set[tuple[str, int]] = set()
    bonus = 0.0
    for act in sorted((a for a in (*ours, *theirs) if a.kind not in ("switch", "pass")), key=order_key):
        actor = (act.side, act.slot)
        mon = mons.get(actor)
        if mon is None or hp.get((act.side, mon.species), 0) <= 0 or actor in flinched:
            continue
        if act.kind == "protect":
            protected.add(actor)
            bonus += -PROTECT_COST if act.side == "us" else PROTECT_COST
        elif act.kind == "redirect":
            redirect[act.side] = actor
        elif act.kind == "helpinghand":
            helped.add((act.side, 1 - act.slot))
        elif act.kind == "status":
            bonus += _status_value(board, act, mons, hp) if act.side == "us" else 0.0
        elif act.kind == "move" and act.move is not None:
            for target in _targets(act, mons, hp, redirect):
                if target in protected:
                    continue
                defender = mons[target]
                damage = field_.damage(act.side, mon, defender, act.move) * (1.5 if actor in helped else 1.0)
                key = (target[0], defender.species)
                hp[key] = max(0.0, hp[key] - damage)
                if act.move.id == "fakeout" and damage > 0:
                    flinched.add(target)

    value = bonus
    for (side, species), before in start.items():
        lost = before - hp[(side, species)]
        knocked = KO_VALUE if before > 0 and hp[(side, species)] <= 0 else 0.0
        value += (lost + knocked) * (1 if side == "them" else -1)
    return value


def _targets(act: Act, mons, hp, redirect) -> list[tuple[str, int]]:
    def alive(key: tuple[str, int]) -> bool:
        mon = mons.get(key)
        return mon is not None and hp.get((key[0], mon.species), 0) > 0

    foe_side = "them" if act.side == "us" else "us"
    if act.move.spread:
        hit = [(foe_side, n) for n in range(2) if alive((foe_side, n))]
        if act.move.hits_ally and alive((act.side, 1 - act.slot)):
            hit.append((act.side, 1 - act.slot))
        return hit
    target = act.target
    if target is None:
        target = (foe_side, 0) if alive((foe_side, 0)) else (foe_side, 1)
    if target[0] == foe_side:
        drawn = redirect.get(foe_side)
        if drawn is not None and alive(drawn):
            target = drawn
        elif not alive(target):  # a move aimed at a fainted foe goes to the other one
            target = (foe_side, 1 - target[1])
    return [target] if alive(target) else []


def _status_value(board: Board, act: Act, mons, hp) -> float:
    move_id = act.move.id if act.move else ""
    if move_id == "tailwind" and "tailwind" not in board.our_side:
        return SETUP_VALUE
    if move_id == "trickroom":
        ours = [speed(m) for k, m in mons.items() if k[0] == "us" and m]
        theirs = [speed(m) for k, m in mons.items() if k[0] == "them" and m]
        slower = bool(ours and theirs) and sum(ours) / len(ours) < sum(theirs) / len(theirs)
        if slower != board.trick_room:  # set it when we are slower, end it when we are faster
            return SETUP_VALUE
        return -SETUP_VALUE
    if move_id in SLEEP and act.target is not None:
        target = mons.get(act.target)
        if target is not None and not target.status and hp.get((act.target[0], target.species), 0) > 0:
            if move_id in ("spore", "sleeppowder") and "grass" in target.types:
                return 0.0
            return SLEEP_VALUE
    return 0.0


def _their_equilibrium(payoff: list[list[float]]) -> list[float]:
    """The opponent's mix from fictitious play on the zero-sum payoff (we maximise, they minimise)."""
    rows, cols = len(payoff), len(payoff[0])
    ours_count, theirs_count = [0] * rows, [0] * cols
    ours_total, theirs_total = [0.0] * cols, [0.0] * rows  # cumulative payoff of each reply / each of our rows
    best_row = max(range(rows), key=lambda i: sum(payoff[i]) / cols)
    for _ in range(FICTITIOUS_ROUNDS):
        ours_count[best_row] += 1
        row = payoff[best_row]
        for j in range(cols):
            ours_total[j] += row[j]
        reply = min(range(cols), key=ours_total.__getitem__)
        theirs_count[reply] += 1
        for i in range(rows):
            theirs_total[i] += payoff[i][reply]
        best_row = max(range(rows), key=theirs_total.__getitem__)
    total = sum(theirs_count)
    return [n / total for n in theirs_count]
