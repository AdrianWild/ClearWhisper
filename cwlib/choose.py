"""Suggest a low-confidence word from candidates the sound and the lips both proposed.

A suggestion is made only when the current word's confidence is below 0.70 and
exactly one other candidate is supported by both the sound alternates and the
lip words at the same time. The transcript word is left unchanged. On 18 GRID
and AMI clips this rule fired 3 times, which is too few to fit a separate
confidence model, so a suggestion is not written in as a sure word.
"""
from __future__ import annotations

from .nbest import LOW_CONFIDENCE, tokens


def _forms(word: dict) -> set[str]:
    """The word itself plus any alternate spellings attached to it."""
    found = set(tokens(word["word"]))
    for alt in word.get("alternates") or []:
        found.update(tokens(alt["word"]))
    found.discard("")
    return found


def _lip_forms(word: dict, lips: list[dict], gap: float = 0.6) -> set[str]:
    """Lip words, and their alternates, whose middle is within `gap` seconds of this word."""
    mid = (word["start"] + word["end"]) / 2
    found = set()
    for lip in lips:
        lip_mid = (lip["start"] + lip["end"]) / 2
        if abs(lip_mid - mid) <= gap:
            found |= _forms(lip)
    return found


def choose(words: list[dict], lips: list[dict] | None = None) -> list[dict]:
    """Return words with a suggested alternate where both sources agree on one."""
    lips = lips or []
    out = []
    for word in words:
        word = dict(word)
        if word.get("confidence", 1) >= LOW_CONFIDENCE or not lips:
            out.append(word)
            continue
        sound = _forms(word)
        seen = _lip_forms(word, lips)
        shared = (sound & seen) - set(tokens(word["word"])) - {""}
        if len(shared) == 1:
            word["suggested"] = next(iter(shared))
        out.append(word)
    return out
