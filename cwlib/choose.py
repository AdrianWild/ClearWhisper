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
    # Each alternate spelling is added to the forms this word can take.
    for alternate in word.get("alternates") or []:
        found.update(tokens(alternate["word"]))
    found.discard("")
    return found


def _lip_forms(word: dict, lips: list[dict], gap: float = 0.6) -> set[str]:
    """Lip words, and their alternates, whose middle is within `gap` seconds of this word."""
    midpoint = (word["start"] + word["end"]) / 2
    found = set()
    # A lip word near this sound word contributes its own forms.
    for lip in lips:
        lip_midpoint = (lip["start"] + lip["end"]) / 2
        if abs(lip_midpoint - midpoint) <= gap:
            found |= _forms(lip)
    return found


def choose(words: list[dict], lips: list[dict] | None = None) -> list[dict]:
    """Return words with a suggested alternate where both sources agree on one."""
    lips = lips or []
    chosen = []
    # Each word is copied. A low-confidence word may gain one suggested alternate.
    for word in words:
        word = dict(word)
        # A confident word, or a file with no lip words, is left as it is.
        if word.get("confidence", 1) >= LOW_CONFIDENCE or not lips:
            chosen.append(word)
            continue
        sound_forms = _forms(word)
        lip_forms = _lip_forms(word, lips)
        shared = (sound_forms & lip_forms) - set(tokens(word["word"])) - {""}
        # Exactly one shared form that is not the current word becomes the suggestion.
        if len(shared) == 1:
            word["suggested"] = next(iter(shared))
        chosen.append(word)
    return chosen
