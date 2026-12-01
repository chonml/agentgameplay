"""A small level-50 damage and speed calculator for VGC doubles.

It gives the executor numbers instead of type-chart guesses: for each move and
target, the expected damage as a share of the target's max HP, and an estimated
speed for every active Pokémon. It is deliberately approximate (the standard
damage formula with STAB, type effectiveness, spread, weather, burn, stat
stages and a handful of common items and abilities; no crits, no rarer
modifiers), and every prompt that shows its numbers says so.

Sets come from the draft: every card in the pool is public (item, ability,
nature, EVs, moves), so both sides' stats can usually be computed exactly.
Unknown EVs count as 0 and an unknown nature as neutral.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

LEVEL = 50

# Attacking type -> defending type -> multiplier (only the entries that are not 1).
TYPE_CHART: dict[str, dict[str, float]] = {
    "normal": {"rock": 0.5, "ghost": 0, "steel": 0.5},
    "fire": {"fire": 0.5, "water": 0.5, "grass": 2, "ice": 2, "bug": 2, "rock": 0.5, "dragon": 0.5, "steel": 2},
    "water": {"fire": 2, "water": 0.5, "grass": 0.5, "ground": 2, "rock": 2, "dragon": 0.5},
    "electric": {"water": 2, "electric": 0.5, "grass": 0.5, "ground": 0, "flying": 2, "dragon": 0.5},
    "grass": {"fire": 0.5, "water": 2, "grass": 0.5, "poison": 0.5, "ground": 2, "flying": 0.5, "bug": 0.5,
              "rock": 2, "dragon": 0.5, "steel": 0.5},
    "ice": {"fire": 0.5, "water": 0.5, "grass": 2, "ice": 0.5, "ground": 2, "flying": 2, "dragon": 2, "steel": 0.5},
    "fighting": {"normal": 2, "ice": 2, "poison": 0.5, "flying": 0.5, "psychic": 0.5, "bug": 0.5, "rock": 2,
                 "ghost": 0, "dark": 2, "steel": 2, "fairy": 0.5},
    "poison": {"grass": 2, "poison": 0.5, "ground": 0.5, "rock": 0.5, "ghost": 0.5, "steel": 0, "fairy": 2},
    "ground": {"fire": 2, "electric": 2, "grass": 0.5, "poison": 2, "flying": 0, "bug": 0.5, "rock": 2, "steel": 2},
    "flying": {"electric": 0.5, "grass": 2, "fighting": 2, "bug": 2, "rock": 0.5, "steel": 0.5},
    "psychic": {"fighting": 2, "poison": 2, "psychic": 0.5, "dark": 0, "steel": 0.5},
    "bug": {"fire": 0.5, "grass": 2, "fighting": 0.5, "poison": 0.5, "flying": 0.5, "psychic": 2, "ghost": 0.5,
            "dark": 2, "steel": 0.5, "fairy": 0.5},
    "rock": {"fire": 2, "ice": 2, "fighting": 0.5, "ground": 0.5, "flying": 2, "bug": 2, "steel": 0.5},
    "ghost": {"normal": 0, "psychic": 2, "ghost": 2, "dark": 0.5},
    "dragon": {"dragon": 2, "steel": 0.5, "fairy": 0},
    "dark": {"fighting": 0.5, "psychic": 2, "ghost": 2, "dark": 0.5, "fairy": 0.5},
    "steel": {"fire": 0.5, "water": 0.5, "electric": 0.5, "ice": 2, "rock": 2, "steel": 0.5, "fairy": 2},
    "fairy": {"fire": 0.5, "fighting": 2, "poison": 0.5, "dragon": 2, "dark": 2, "steel": 0.5},
}

# Defender abilities that make a type deal no damage.
ABILITY_IMMUNITY = {
    "levitate": "ground", "eartheater": "ground",
    "flashfire": "fire", "wellbakedbody": "fire",
    "waterabsorb": "water", "stormdrain": "water", "dryskin": "water",
    "voltabsorb": "electric", "lightningrod": "electric", "motordrive": "electric",
    "sapsipper": "grass",
}

# Damaging spread moves that also hit the user's ally (Showdown target "allAdjacent"),
# used when the server does not say a move's target class.
HITS_ALLY = frozenset({
    "earthquake", "surf", "discharge", "bulldoze", "explosion", "selfdestruct", "magnitude", "lavaplume",
    "sludgewave", "boomburst", "paraboliccharge", "petalblizzard", "searingshot",
    "synchronoise", "mindblown", "mistyexplosion", "brutalswing",
})

# Moves whose listed base power undersells them: expected hits, and always-critical moves (x1.5).
MOVE_FACTOR = {
    "surgingstrikes": 4.5, "wickedblow": 1.5, "flowertrick": 1.5, "frostbreath": 1.5, "stormthrow": 1.5,
    "dragondarts": 2, "dualwingbeat": 2, "tachyoncutter": 2, "doublehit": 2, "doublekick": 2, "dualchop": 2,
    "twinbeam": 2, "doubleironbash": 2, "bonemerang": 2, "geargrind": 2,
    "iciclespear": 3.1, "bulletseed": 3.1, "rockblast": 3.1, "scaleshot": 3.1, "pinmissile": 3.1,
    "tailslap": 3.1, "watershuriken": 3.1, "armthrust": 3.1, "bonerush": 3.1,
    "tripleaxel": 6, "triplekick": 6, "populationbomb": 6,
}
PARADOX = ("protosynthesis", "quarkdrive")

NATURES = {  # nature -> (raised stat, lowered stat)
    "lonely": ("atk", "def"), "brave": ("atk", "spe"), "adamant": ("atk", "spa"), "naughty": ("atk", "spd"),
    "bold": ("def", "atk"), "relaxed": ("def", "spe"), "impish": ("def", "spa"), "lax": ("def", "spd"),
    "timid": ("spe", "atk"), "hasty": ("spe", "def"), "jolly": ("spe", "spa"), "naive": ("spe", "spd"),
    "modest": ("spa", "atk"), "mild": ("spa", "def"), "quiet": ("spa", "spe"), "rash": ("spa", "spd"),
    "calm": ("spd", "atk"), "gentle": ("spd", "def"), "sassy": ("spd", "spe"), "careful": ("spd", "spa"),
}
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
_STAT_ALIASES = {"attack": "atk", "defense": "def", "special-attack": "spa", "spattack": "spa", "specialattack": "spa",
                 "special-defense": "spd", "spdefense": "spd", "specialdefense": "spd", "speed": "spe"}


def ident(value: object) -> str:
    """Showdown-style id: lowercase letters and digits only ("Landorus-Therian" -> "landorustherian").
    An enum-like "PokemonType.FIRE" keeps only the last part."""
    text = str(value or "").rsplit(".", 1)[-1]
    return re.sub(r"[^a-z0-9]", "", text.lower())


def effectiveness(move_type: str, defender_types: tuple[str, ...]) -> float:
    row = TYPE_CHART.get(ident(move_type), {})
    multiplier = 1.0
    for defender in defender_types:
        multiplier *= row.get(ident(defender), 1.0)
    return multiplier


def stat_value(name: str, base: int, *, ev: int = 0, iv: int = 31, nature: str | None = None) -> int:
    core = (2 * base + iv + ev // 4) * LEVEL // 100
    if name == "hp":
        return core + LEVEL + 10
    raised, lowered = NATURES.get(ident(nature), (None, None))
    factor = 1.1 if name == raised else 0.9 if name == lowered else 1.0
    return int((core + 5) * factor)


def stage_factor(stage: int) -> float:
    stage = max(-6, min(6, int(stage or 0)))
    return (2 + stage) / 2 if stage >= 0 else 2 / (2 - stage)


def norm_stats(raw: object) -> dict[str, int]:
    """A stats or EVs dict with keys normalised to hp/atk/def/spa/spd/spe."""
    out: dict[str, int] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            name = _STAT_ALIASES.get(str(key).lower(), str(key).lower())
            if name in STATS and isinstance(value, (int, float)) and not isinstance(value, bool):
                out[name] = int(value)
    return out


@dataclass
class Battler:
    species: str
    types: tuple[str, ...]
    stats: dict[str, int]  # actual stats at level 50 (computed from the set when not given)
    hp_fraction: float = 1.0
    status: str | None = None
    boosts: dict[str, int] = field(default_factory=dict)
    ability: str | None = None
    item: str | None = None

    @classmethod
    def build(cls, *, species: str, types, base_stats=None, stats=None, evs=None, nature=None,
              hp_fraction: float = 1.0, status=None, boosts=None, ability=None, item=None) -> Battler:
        given = norm_stats(stats)
        base, ev = norm_stats(base_stats), norm_stats(evs)
        computed = {name: stat_value(name, base[name], ev=ev.get(name, 0), nature=nature) for name in base}
        return cls(
            species=ident(species), types=tuple(ident(t) for t in (types or ()) if ident(t)),
            stats={**computed, **given}, hp_fraction=max(0.0, min(1.0, float(hp_fraction))),
            status=ident(status) or None, boosts=norm_stats(boosts), ability=ident(ability) or None,
            item=ident(item) or None,
        )

    def stat(self, name: str) -> float:
        value = float(self.stats.get(name, 100))
        if name != "hp":
            value *= stage_factor(self.boosts.get(name, 0))
            if self.ability in PARADOX and self.item == "boosterenergy" and name == self._paradox_stat():
                value *= 1.5 if name == "spe" else 1.3
        if name == "atk" and self.ability in ("hugepower", "purepower"):
            value *= 2
        if (name == "atk" and self.item == "choiceband") or (name == "spa" and self.item == "choicespecs"):
            value *= 1.5
        if name == "spd" and self.item == "assaultvest":
            value *= 1.5
        return value

    def _paradox_stat(self) -> str:
        """The stat Booster Energy raises: the highest one (ties go to the earlier stat)."""
        return max(("atk", "def", "spa", "spd", "spe"), key=lambda n: (self.stats.get(n, 0), -STATS.index(n)))


@dataclass(frozen=True)
class Move:
    id: str
    type: str
    category: str  # "physical" | "special" | "status"
    base_power: int
    spread: bool = False  # hits both foes (and, for some moves, the ally) at 0.75 power
    hits_ally: bool = False


def damage_range(attacker: Battler, defender: Battler, move: Move, *, weather: str | None = None) -> tuple[float, float]:
    """(min, max) damage as a fraction of the defender's max HP; (0, 0) for no damage."""
    if move.category not in ("physical", "special") or move.base_power <= 0:
        return 0.0, 0.0
    move_type = ident(move.type)
    if ABILITY_IMMUNITY.get(defender.ability or "") == move_type:
        return 0.0, 0.0
    type_factor = effectiveness(move_type, defender.types)
    if type_factor == 0:
        return 0.0, 0.0
    physical = move.category == "physical"
    attack = attacker.stat("atk" if physical else "spa")
    defense = max(1.0, defender.stat("def" if physical else "spd"))
    base = (2 * LEVEL // 5 + 2) * move.base_power * attack / defense / 50 + 2
    factor = type_factor
    if move.spread:
        factor *= 0.75
    if move_type in attacker.types:
        factor *= 2.0 if attacker.ability == "adaptability" else 1.5
    weather = ident(weather)
    if weather in ("sunnyday", "desolateland", "sun"):
        factor *= {"fire": 1.5, "water": 0.5}.get(move_type, 1.0)
    elif weather in ("raindance", "primordialsea", "rain"):
        factor *= {"water": 1.5, "fire": 0.5}.get(move_type, 1.0)
    if physical and attacker.status == "brn" and attacker.ability != "guts":
        factor *= 0.5
    if attacker.item == "lifeorb":
        factor *= 1.3
    if attacker.item == "expertbelt" and type_factor > 1:
        factor *= 1.2
    if defender.ability == "thickfat" and move_type in ("fire", "ice"):
        factor *= 0.5
    factor *= MOVE_FACTOR.get(move.id, 1.0)
    if move.id == "knockoff" and defender.item:
        factor *= 1.5
    if move.id == "facade" and attacker.status:
        factor *= 2
    hp = max(1.0, float(defender.stats.get("hp", 150)))
    top = base * factor / hp
    return round(top * 0.85, 3), round(top, 3)


def speed(battler: Battler, *, tailwind: bool = False) -> int:
    value = battler.stat("spe")
    if tailwind:
        value *= 2
    if battler.status == "par":
        value *= 0.5
    if battler.item == "choicescarf":
        value *= 1.5
    return int(value)
