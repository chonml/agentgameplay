"""Append-only JSONL log of every decision: who decided, how, how long, what it cost.

It records only game facts and choices (never keys, prompts or opponent chat),
so it can be shared with the course to show the model made the decisions, and
it is the source for the "LLM share" and fallback-rate numbers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


class DecisionLog:
    def __init__(self, path: Path | str | None) -> None:
        self._path = Path(path) if path else None
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path | None:
        return self._path

    def write(self, **fields: object) -> None:
        if not self._path:
            return
        line = json.dumps({"ts": round(time.time(), 3), **fields}, ensure_ascii=False, default=str)
        with open(self._path, "a", encoding="utf-8") as handle:  # one short append: safe across worker processes
            handle.write(line + "\n")
