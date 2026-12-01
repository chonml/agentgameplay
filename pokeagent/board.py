"""Read a Pokémon observation into what the models need, and play a sensible move without them.

``SetBook`` remembers every set seen in the draft and at Team Preview (the draft
pool is public, so the opponent's items, abilities, natures, EVs and moves are
known). ``Board`` reads one battle observation (GameAPI's ``pokemon_adapter``
shapes, documented in SKILLS/POKEMON.md) into compact prompt JSON, adds damage
estimates to each legal move, and picks a best-damage move for the fallback.

Parsing is tolerant: a missing or oddly shaped field degrades to "unknown" and
never raises, because a parse error would cost a turn on a clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .calc import (
    HITS_ALLY,
    Battler,
    Move,
    damage_range,
    effectiveness,
    ident,
    norm_stats,
    speed,
)

SET_KEYS = ("species", "item", "ability", "nature", "evs", "moves")


@dataclass
class SetBook:
    """Known sets by species id, and which side drafted each species."""

    sets: dict[str, dict] = field(default_factory=dict)
    ours: set[str] = field(default_factory=set)
    theirs: set[str] = field(default_factory=set)

    def learn(self, observation: dict, me: str | None) -> None:
        for card in observation.get("available_cards") or []:
            self._add(card)
        rosters = observation.get("rosters")
        if isinstance(rosters, dict):
            for owner, cards in rosters.items():
                side = self.ours if owner == me else self.theirs
                for card in cards or []:
                    if isinstance(card, dict) and card.get("species"):
                        side.add(ident(card["species"]))
                        self._add(card)
        for key, side in (("your_roster", self.ours), ("opponent_roster", self.theirs)):
            for card in observation.get(key) or []:
                if isinstance(card, dict) and (card.get("species") or card.get("name")):
                    side.add(ident(card.get("species") or card.get("name")))
                    self._add(card)

    def _add(self, card: object) -> None:
        if not isinstance(card, dict):
            return
        species = ident(card.get("species") or card.get("name"))
        if not species:
            return
        known = self.sets.setdefault(species, {})
        for key, value in card.items():
            if value not in (None, "", [], {}) and (key in SET_KEYS or key in ("types", "base_stats", "card_id", "name")):
                known[key] = value

    def get(self, species: object) -> dict:
        return self.sets.get(ident(species), {})

    def public_set(self, species: object) -> dict:
        """The set as the prompt shows it: name, item, ability, nature, non-zero EVs, moves."""
        known = self.get(species)
        out = {key: known[key] for key in ("species", "item", "ability", "nature", "moves") if known.get(key)}
        evs = {k: v for k, v in norm_stats(known.get("evs")).items() if v}
        if evs:
            out["evs"] = evs
        return out


def _items(container: object) -> list[dict]:
    """A team as a list of summaries, whether the server sent a list or a dict keyed like "p1: Garchomp"."""
    if isinstance(container, dict):
        return [v for v in container.values() if isinstance(v, dict)]
    if isinstance(container, list):
        return [v for v in container if isinstance(v, dict)]
    return []


def _hp(summary: dict) -> float:
    fraction = summary.get("current_hp_fraction")
    if isinstance(fraction, (int, float)) and not isinstance(fraction, bool):
        return max(0.0, min(1.0, float(fraction)))
    current, maximum = summary.get("current_hp"), summary.get("max_hp")
    if isinstance(current, (int, float)) and isinstance(maximum, (int, float)) and maximum > 0:
        return max(0.0, min(1.0, current / maximum))
    return 0.0 if summary.get("fainted") else 1.0


def _known(value: object) -> str | None:
    text = ident(value)
    return None if text in ("", "none", "unknown", "unknownitem", "unknownability") else text


def _keys(value: object) -> list[str]:
    """Weather / fields / side conditions as ids, from a dict ({"TAILWIND": 3}), a list or a string."""
    if isinstance(value, dict):
        return [ident(k) for k in value]
    if isinstance(value, (list, tuple)):
        return [ident(v) for v in value]
    return [ident(value)] if value else []


def _in_battle(observation: dict, brought: set[str] | None) -> list[dict]:
    team = _items(observation.get("team"))
    switches = observation.get("available_switches")
    if isinstance(switches, list):
        keep = {ident(s.get("species")) for slot in switches if isinstance(slot, list) for s in slot if isinstance(s, dict)}
        active = observation.get("active_pokemon")
        keep |= {ident(s.get("species")) for s in (active if isinstance(active, list) else [active]) if isinstance(s, dict)}
        keep |= {ident(s.get("species")) for s in team if s.get("fainted")}
    elif brought:
        keep = set(brought)
    else:
        return team
    return [s for s in team if ident(s.get("species") or s.get("name")) in keep]


@dataclass
class Board:
    turn: int
    ours: list[dict | None]  # [slot 0, slot 1] summaries (None when empty)
    theirs: list[dict | None]  # [position A (target 1), position B (target 2)]
    our_team: list[dict]
    their_team: list[dict]
    weather: str | None
    fields: list[str]
    our_side: list[str]
    their_side: list[str]
    clock: dict
    moves_meta: list[list[dict]]  # per slot: the observation's available_moves (may carry "target")
    sets: SetBook

    @classmethod
    def parse(cls, observation: dict, sets: SetBook, brought: set[str] | None = None) -> Board:
        """``team`` lists the whole roster of 6, not the 4 brought into the battle; only those 4 are kept:
        the ones on the field, in the switch options or fainted (which can only be brought ones), or,
        when the server sends no switch options, ``brought`` (the lineup we chose)."""
        def pair(value) -> list[dict | None]:
            items = value if isinstance(value, list) else [value]
            items = [v if isinstance(v, dict) else None for v in items][:2]
            return items + [None] * (2 - len(items))

        moves = observation.get("available_moves")
        moves_meta = [[m for m in slot if isinstance(m, dict)] if isinstance(slot, list) else []
                      for slot in (moves if isinstance(moves, list) and moves and isinstance(moves[0], list) else [[], []])]
        weather = _keys(observation.get("weather"))
        turn = observation.get("turn")
        return cls(
            turn=turn if isinstance(turn, int) else 0,
            ours=pair(observation.get("active_pokemon")),
            theirs=pair(observation.get("opponent_active_pokemon")),
            our_team=_in_battle(observation, brought),
            their_team=_items(observation.get("opponent_team")),
            weather=weather[0] if weather else None,
            fields=_keys(observation.get("fields")),
            our_side=_keys(observation.get("side_conditions")),
            their_side=_keys(observation.get("opponent_side_conditions")),
            clock=observation.get("clock") if isinstance(observation.get("clock"), dict) else {},
            moves_meta=(moves_meta + [[], []])[:2],
            sets=sets,
        )

    # -- facts ------------------------------------------------------------------------------

    @property
    def trick_room(self) -> bool:
        return "trickroom" in self.fields

    def battler(self, summary: dict | None) -> Battler | None:
        if not summary or summary.get("fainted"):
            return None
        species = summary.get("species") or summary.get("name") or ""
        known = self.sets.get(species)
        return Battler.build(
            species=species, types=summary.get("types") or known.get("types") or (),
            base_stats=summary.get("base_stats") or known.get("base_stats"), stats=summary.get("stats"),
            evs=known.get("evs"), nature=known.get("nature"), hp_fraction=_hp(summary), status=summary.get("status"),
            boosts=summary.get("boosts"), ability=_known(summary.get("ability")) or known.get("ability"),
            item=_known(summary.get("item")) or known.get("item"),
        )

    def fainted(self) -> tuple[int, int]:
        return (sum(1 for s in self.our_team if s.get("fainted")), sum(1 for s in self.their_team if s.get("fainted")))

    def remaining(self) -> tuple[int, int]:
        """Pokémon still able to fight: ours from the team, theirs out of the 4 they brought."""
        ours = sum(1 for s in self.our_team if not s.get("fainted")) or 4
        return ours, 4 - self.fainted()[1]

    def speeds(self) -> list[tuple[str, int]]:
        """Active Pokémon in move order (fastest first; reversed under Trick Room)."""
        out = []
        for label, side, tailwind in (("you", self.ours, "tailwind" in self.our_side),
                                      ("foe", self.theirs, "tailwind" in self.their_side)):
            for summary in side:
                battler = self.battler(summary)
                if battler is not None and battler.stats.get("spe"):
                    out.append((f"{battler.species} ({label})", speed(battler, tailwind=tailwind)))
        return sorted(out, key=lambda item: item[1], reverse=not self.trick_room)

    # -- prompt -------------------------------------------------------------------------------

    def _mon(self, summary: dict | None, *, side: str) -> dict | None:
        battler = self.battler(summary)
        if battler is None:
            return None
        tailwind = "tailwind" in (self.our_side if side == "you" else self.their_side)
        out: dict = {"species": battler.species, "hp": round(battler.hp_fraction * 100), "types": list(battler.types)}
        if battler.status:
            out["status"] = battler.status
        boosts = {k: v for k, v in battler.boosts.items() if v}
        if boosts:
            out["boosts"] = boosts
        for key in ("item", "ability"):
            if getattr(battler, key):
                out[key] = getattr(battler, key)
        if battler.stats.get("spe"):
            out["speed_est"] = speed(battler, tailwind=tailwind)
        if side == "foe":
            moves = self.sets.get(battler.species).get("moves") or summary.get("moves")
            if moves:
                out["moves"] = [ident(m) for m in list(moves)[:4]]
        return out

    def prompt(self) -> dict:
        def bench(team: list[dict], active: list[dict | None]) -> list[dict]:
            active_ids = {ident((a or {}).get("species")) for a in active if a}
            return [{"species": ident(s.get("species") or s.get("name")), "hp": round(_hp(s) * 100),
                     **({"status": ident(s["status"])} if s.get("status") else {})}
                    for s in team if not s.get("fainted") and ident(s.get("species") or s.get("name")) not in active_ids]

        seen = {ident(s.get("species") or s.get("name")) for s in self.their_team}
        ours_left, theirs_left = self.remaining()
        return {
            "turn": self.turn,
            "field": {"weather": self.weather, "fields": self.fields, "trick_room": self.trick_room,
                      "your_side": self.our_side, "their_side": self.their_side},
            "your_active": [{"slot": i, **mon} if (mon := self._mon(s, side="you")) else None
                            for i, s in enumerate(self.ours)],
            "their_active": [{"target": i + 1, **mon} if (mon := self._mon(s, side="foe")) else None
                             for i, s in enumerate(self.theirs)],
            "your_bench": bench(self.our_team, self.ours),
            "their_bench_seen": bench(self.their_team, self.theirs),
            "their_roster_unseen": sorted(self.sets.theirs - seen),
            "pokemon_left": {"yours": ours_left, "theirs": theirs_left},
            "move_order": [f"{name} {value}" for name, value in self.speeds()],
        }

    # -- move estimates -------------------------------------------------------------------------

    def move_of(self, slot: int, option: dict) -> Move:
        move_id = ident(option.get("move_id"))
        meta = next((m for m in self.moves_meta[slot] if ident(m.get("id") or m.get("move_id")) == move_id), {})
        target_class = ident(meta.get("target"))
        targets = option.get("targets") or []
        spread = target_class in ("alladjacent", "alladjacentfoes") or (targets == [0] and (option.get("base_power") or 0) > 0)
        return Move(
            id=move_id, type=ident(option.get("move_type") or meta.get("type")),
            category=ident(option.get("category") or meta.get("category")),
            base_power=int(option.get("base_power") or meta.get("base_power") or 0), spread=spread,
            hits_ally=spread and (target_class == "alladjacent" or move_id in HITS_ALLY),
        )

    def _estimate(self, attacker: Battler, defender: Battler, move: Move) -> dict:
        low, high = damage_range(attacker, defender, move, weather=self.weather)
        out = {"dmg": f"{round(low * 100)}-{round(high * 100)}%"}
        factor = effectiveness(move.type, defender.types)
        if low == high == 0:
            out["dmg"] = "0% (immune)" if move.category in ("physical", "special") else "0%"
        elif factor != 1:
            out["eff"] = f"{factor:g}x"
        if high > 0 and high >= defender.hp_fraction:
            out["ko"] = "likely" if low >= defender.hp_fraction else "possible"
        return out

    def annotate(self, slot: int, option: dict, shown: dict) -> dict:
        """``shown`` (the option as the prompt shows it) with damage estimates added to a damaging move."""
        attacker = self.battler(self.ours[slot])
        if shown.get("type") != "move" or attacker is None:
            return shown
        move = self.move_of(slot, option)
        if move.category not in ("physical", "special") or move.base_power <= 0:
            return shown
        out = dict(shown)
        if move.spread:
            hits = {}
            for summary in self.theirs:
                defender = self.battler(summary)
                if defender is not None:
                    hits[f"OPPONENT {defender.species}"] = self._estimate(attacker, defender, move)
            ally = self.battler(self.ours[1 - slot])
            if move.hits_ally and ally is not None:
                hits[f"ALLY {ally.species}"] = self._estimate(attacker, ally, move)
            out["spread_hits"] = hits
            return out
        targets = []
        for entry in shown.get("targets") or []:
            number = entry.get("target") if isinstance(entry, dict) else entry
            defender = self._defender(number)
            label = entry if isinstance(entry, dict) else {"target": number}
            targets.append({**label, **(self._estimate(attacker, defender, move) if defender else {})})
        out["targets"] = targets
        return out

    def _defender(self, target: object) -> Battler | None:
        if not isinstance(target, int) or isinstance(target, bool) or target == 0:
            return None
        if target > 0:
            return self.battler(self.theirs[target - 1]) if target <= 2 else None
        return self.battler(self.ours[-target - 1]) if target >= -2 else None

    def best_answer(self, slots: list[dict]) -> dict:
        """A deterministic doubles answer: per slot, the move and target with the best expected
        damage (KOs first, own side penalised); else the first switch; else pass."""
        answer: dict = {}
        taken: str | None = None
        for number, slot in enumerate(slots):
            options = slot.get("options") or []
            best: tuple[float, int, int | None] | None = None
            attacker = self.battler(self.ours[number])
            for index, option in enumerate(options):
                if option.get("type") != "move":
                    continue
                score, target = self._score(number, option, attacker)
                if best is None or score > best[0]:
                    best = (score, index, target)
            if best is not None:
                answer[f"slot_{number}"] = {"option": best[1], "target": best[2]}
                continue
            switch = next((i for i, o in enumerate(options) if o.get("type") == "switch" and o.get("species") != taken), None)
            if switch is not None:
                taken = options[switch].get("species")
                answer[f"slot_{number}"] = {"option": switch, "target": None}
                continue
            passing = next((i for i, o in enumerate(options) if o.get("type") == "pass"), 0)
            answer[f"slot_{number}"] = {"option": passing, "target": None}
        return answer

    def _score(self, slot: int, option: dict, attacker: Battler | None) -> tuple[float, int | None]:
        targets = [t for t in (option.get("targets") or []) if isinstance(t, int) and not isinstance(t, bool)]
        default = next((t for t in targets if t > 0), targets[0] if targets else None)
        if attacker is None:
            return 0.0, default
        move = self.move_of(slot, option)
        if move.category not in ("physical", "special") or move.base_power <= 0:
            return 0.01, default  # status moves only beat doing nothing

        def value(defender: Battler | None) -> float:
            if defender is None:
                return 0.0
            low, high = damage_range(attacker, defender, move, weather=self.weather)
            dealt = min((low + high) / 2, defender.hp_fraction)
            return dealt + (0.5 if low >= defender.hp_fraction > 0 else 0.0)

        if move.spread:
            total = sum(value(self.battler(s)) for s in self.theirs)
            if move.hits_ally:
                total -= 1.5 * value(self.battler(self.ours[1 - slot]))
            return total, (0 if 0 in targets else default)
        scored = [(value(self._defender(t)) * (1 if t > 0 else -1.5), t) for t in targets]
        return max(scored) if scored else (0.0, default)
