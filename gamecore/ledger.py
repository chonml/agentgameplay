"""Spend ledger and governor.

Every API response's token usage is priced and appended to a SQLite file, so the
total survives restarts and is shared by the per-game worker processes (one OS
process per seat). The governor turns that total into the strongest model tier
the agent may still use and, at the cap, stops model calls entirely.

Prices are USD per million tokens, from the Claude API pricing page as of
2026-12-02. They are estimates: the Anthropic Console workspace limit is the
hard cap, this ledger is the early warning that sits below it. Cache reads are
priced at 0.1x input and 5-minute cache writes at 1.25x input. The 0.1x read
factor over-counts the models that charge less for reads (0.05x on Opus 5.5
and Sonnet 5.5, 0.025x on Fable 5.2), which is the safe direction.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .config import TIERS

PRICES_PER_MTOK = {  # model id -> (input, output)
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
}
# An unknown model is priced at the highest known input and output rates:
# over-estimating spend is the safe error for a budget guard. Taking the max
# keeps that true when a pricier model is added to the table.
UNKNOWN_MODEL_PRICE = (
    max(price_in for price_in, _ in PRICES_PER_MTOK.values()),
    max(price_out for _, price_out in PRICES_PER_MTOK.values()),
)
CACHE_READ_FACTOR = 0.10
CACHE_WRITE_FACTOR = 1.25

# Fraction of the cap at which the strongest allowed tier steps down.
STRONG_UNTIL = 0.50
MAIN_UNTIL = 0.75
FAST_UNTIL = 1.00


def price_usd(model: str, *, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
    price_in, price_out = PRICES_PER_MTOK.get(model, UNKNOWN_MODEL_PRICE)
    cost = (
        input_tokens * price_in
        + cache_read * price_in * CACHE_READ_FACTOR
        + cache_write * price_in * CACHE_WRITE_FACTOR
        + output_tokens * price_out
    )
    return cost / 1_000_000


class Ledger:
    """Append-only token and dollar log in SQLite (WAL, one short connection per call)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS spend ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, game_id TEXT NOT NULL, "
                "kind TEXT NOT NULL, model TEXT NOT NULL, input_tokens INTEGER NOT NULL, "
                "output_tokens INTEGER NOT NULL, cache_read INTEGER NOT NULL, cache_write INTEGER NOT NULL, "
                "usd REAL NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return closing_connection(self.path)

    def record(
        self, *, game_id: str, kind: str, model: str, input_tokens: int, output_tokens: int,
        cache_read: int = 0, cache_write: int = 0,
    ) -> float:
        usd = price_usd(
            model, input_tokens=input_tokens, output_tokens=output_tokens,
            cache_read=cache_read, cache_write=cache_write,
        )
        with self._connect() as db:
            db.execute(
                "INSERT INTO spend (ts, game_id, kind, model, input_tokens, output_tokens, cache_read, "
                "cache_write, usd) VALUES (?,?,?,?,?,?,?,?,?)",
                (time.time(), game_id, kind, model, input_tokens, output_tokens, cache_read, cache_write, usd),
            )
        return usd

    def total_usd(self) -> float:
        with self._connect() as db:
            return float(db.execute("SELECT COALESCE(SUM(usd), 0) FROM spend").fetchone()[0])

    def summary(self) -> dict:
        """Totals for a spend report: calls, dollars, tokens and the cache-read share of input."""
        with self._connect() as db:
            calls, usd, inp, out, read, write = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(usd),0), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), "
                "COALESCE(SUM(cache_read),0), COALESCE(SUM(cache_write),0) FROM spend"
            ).fetchone()
        prompt = inp + read + write
        return {"calls": calls, "usd": usd, "input_tokens": inp, "output_tokens": out, "cache_read_tokens": read,
                "cache_write_tokens": write, "cache_read_share": (read / prompt) if prompt else 0.0}

    def game_usd(self, game_id: str) -> float:
        with self._connect() as db:
            row = db.execute("SELECT COALESCE(SUM(usd), 0) FROM spend WHERE game_id = ?", (game_id,)).fetchone()
        return float(row[0])


class _Conn:
    """sqlite3 connection that commits and *closes* when used as a context manager."""

    def __init__(self, path: Path) -> None:
        self._db = sqlite3.connect(path, timeout=30)

    def __enter__(self) -> sqlite3.Connection:
        return self._db

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                self._db.commit()
            else:
                self._db.rollback()
        finally:
            self._db.close()


def closing_connection(path: Path) -> _Conn:
    return _Conn(path)


@dataclass(frozen=True)
class Decision:
    """What the governor allows for one request."""

    tier: str | None  # None: no model call may be made
    reason: str


class Governor:
    """Clamps a requested tier to what the remaining budget allows."""

    def __init__(self, ledger: Ledger, *, cap_usd: float, per_game_usd: float) -> None:
        self.ledger = ledger
        self.cap_usd = cap_usd
        self.per_game_usd = per_game_usd

    def max_tier(self, game_id: str) -> Decision:
        total = self.ledger.total_usd()
        if self.cap_usd <= 0 or total >= self.cap_usd * FAST_UNTIL:
            return Decision(None, f"spend cap reached (${total:.2f} of ${self.cap_usd:.2f})")
        ceiling = "strong" if total < self.cap_usd * STRONG_UNTIL else "main" if total < self.cap_usd * MAIN_UNTIL else "fast"
        game = self.ledger.game_usd(game_id)
        if self.per_game_usd > 0:
            if game >= self.per_game_usd * 2:
                return Decision(None, f"per-game cap reached (${game:.2f})")
            if game >= self.per_game_usd:
                ceiling = "fast"
        return Decision(ceiling, "ok")

    def clamp(self, game_id: str, requested: str) -> Decision:
        allowed = self.max_tier(game_id)
        if allowed.tier is None:
            return allowed
        index = min(TIERS.index(requested), TIERS.index(allowed.tier))
        return Decision(TIERS[index], "ok" if TIERS[index] == requested else f"{requested} lowered to {TIERS[index]}")
