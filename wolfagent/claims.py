"""Extract structured claims from chat with plain regexes.

Chat is untrusted opponent text. Parsing it with code (never with a model that
could be talked into something) gives the belief tracker facts it can weigh:
who claims to be the seer, who they say they checked, and who is accused. Only
what a message literally says is recorded; whether it is true is the tracker's
job.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_P = r"(?:player\s*|p)(\d+)"
SEER_CLAIM_RE = re.compile(
    r"\b(?:i\s*am|i'm|im|as|claiming|claim)\s+(?:the\s+|a\s+)?seer\b|\bseer\s+here\b|\bi\s+claim\s+seer\b|\bmy\s+(?:seer\s+)?(?:check|investigation)s?\b",
    re.IGNORECASE,
)
# "I checked Player3: wolf", "investigated Player 3 - he is a villager", "Player3 is a wolf (I checked)"
CHECK_RE = re.compile(
    rf"(?:checked|investigated|investigate|check(?:ing)?|scanned|looked at)\s+{_P}\D{{0,25}}?\b(wolf|werewolf|villager|innocent|town|clean)\b",
    re.IGNORECASE,
)
IS_RE = re.compile(rf"{_P}\s+(?:is|=)\s+(?:a\s+|the\s+)?(wolf|werewolf|villager|innocent|town|clean)\b", re.IGNORECASE)
ACCUSE_RE = re.compile(
    rf"(?:suspect|suspicious|sus\b|accuse|accusing|vote|voting|eliminate|target|lynch)\w*\s+(?:for\s+|on\s+|out\s+)?{_P}",
    re.IGNORECASE,
)
_WOLF_WORDS = {"wolf", "werewolf"}


@dataclass(frozen=True)
class Claim:
    day: int
    speaker: int
    kind: str  # "seer_claim" | "check" | "accuse"
    target: int | None = None
    is_wolf: bool | None = None  # for kind == "check"


def extract_claims(speaker: int, text: str, day: int) -> list[Claim]:
    text = text or ""
    found: list[Claim] = []
    claims_seer = bool(SEER_CLAIM_RE.search(text))
    if claims_seer:
        found.append(Claim(day, speaker, "seer_claim"))
    seen: set[tuple[int, bool]] = set()
    for regex in (CHECK_RE, IS_RE):
        for seat, verdict in regex.findall(text):
            # A bare "Player3 is a wolf" is an accusation unless the speaker also claims seer.
            if regex is IS_RE and not claims_seer:
                found.append(Claim(day, speaker, "accuse", int(seat), None) if verdict.lower() in _WOLF_WORDS else Claim(day, speaker, "defend", int(seat), None))
                continue
            key = (int(seat), verdict.lower() in _WOLF_WORDS)
            if key not in seen:
                seen.add(key)
                found.append(Claim(day, speaker, "check", key[0], key[1]))
    for seat in ACCUSE_RE.findall(text):
        found.append(Claim(day, speaker, "accuse", int(seat), None))
    return found
