"""Combining audio words and lip-read words (Phase 6).

Words are dicts with word, start, end, confidence (0..1, calibrated) and source.

1. Source choice per stretch (quality regions from cwlib/quality.py). In stretches
   labelled audio_poor or no_audio that have lip words, the source with the larger
   expected net gain  sum(2*confidence - 1)  (expected right words minus expected
   wrong words) supplies the words. Everywhere else the sound's words are kept.
   Word-by-word swapping was tried first and helped much less (docs/PLAN.md, Phase 6).
2. Agreement: a kept word whose same word was also produced by the other source,
   at about the same time, becomes source "both" with confidence
   1 - (1-pa)(1-pv), capped at CAP.
3. Sync check: over rolling 30-second spans, the share of lip words that the sound
   also produced. Genuine AMI footage averages ~24% per 5-s window; footage whose
   sound comes from a different clip averages ~3%. A span with at least
   SYNC_MIN_WINDOWS (8) 5-s windows of overlapping speech and mean agreement below
   SYNC_THRESHOLD is reported as a "low_agreement" mismatch (possible dubbing,
   lip-sync fake, or the visible face isn't the one talking).
"""
from __future__ import annotations

import re

CAP = 0.99
PAIR_GAP = 0.6           # seconds between word starts to count as "the same word"
SYNC_WINDOW = 5.0
SYNC_SPAN = 60.0
SYNC_MIN_WINDOWS = 8
SYNC_THRESHOLD = 0.05


def norm(word: str) -> str:
    """Letters and digits only, so 'Hello,' and 'hello' count as the same word."""
    return re.sub(r"[^a-z0-9']", "", word.lower().replace("’", "'"))


def _mid(word):
    return (word["start"] + word["end"]) / 2


def _gain(words):
    """Expected right words minus expected wrong words."""
    return sum(2 * word["confidence"] - 1 for word in words)


def _partner(word, others):
    """The other source's same word, if it starts within PAIR_GAP seconds."""
    wanted = norm(word["word"])
    best = None
    for other in others:
        if norm(other["word"]) == wanted and abs(other["start"] - word["start"]) < PAIR_GAP:
            if best is None or abs(other["start"] - word["start"]) < abs(best["start"] - word["start"]):
                best = other
    return best


def fuse(audio: list[dict], lips: list[dict], regions: list[dict], **_ignored):
    """Return (combined words, mismatch flags). Poor-sound stretches may take the lip words."""
    out = []
    for index, region in enumerate(regions):
        last = index == len(regions) - 1
        # A word belongs to the region that contains its midpoint. The last region also keeps a word past its end.
        inside = (lambda word, region=region, last=last:
                  region["start"] <= _mid(word) < region["end"] or (last and _mid(word) >= region["end"]))
        audio_here = [word for word in audio if inside(word)]
        lips_here = [word for word in lips if inside(word)]
        use_lips = (region["label"] in ("audio_poor", "no_audio") and lips_here
                    and _gain(lips_here) > _gain(audio_here))
        keep, other = (lips_here, audio_here) if use_lips else (audio_here, lips_here)
        for word in keep:
            word = dict(word)
            partner = _partner(word, other)
            if partner is not None:
                if use_lips:
                    audio_confidence, lip_confidence = partner["confidence"], word["confidence"]
                else:
                    audio_confidence, lip_confidence = word["confidence"], partner["confidence"]
                word["confidence"] = min(CAP, 1 - (1 - audio_confidence) * (1 - lip_confidence))
                word["confidence_audio"], word["confidence_lips"] = audio_confidence, lip_confidence
                word["source"] = "both"
            out.append(word)
    words = sorted(out, key=lambda word: word["start"])
    return words, sync_check(audio, lips)


def agreement_windows(audio: list[dict], lips: list[dict], win: float = SYNC_WINDOW):
    """[(window start, share of lip words the sound also produced)] for windows
    where both sources have at least 3 words."""
    if not lips or not audio:
        return []
    end = max(w["end"] for w in lips)
    out, t = [], 0.0
    while t < end:
        lw = [w for w in lips if t <= w["start"] < t + win]
        aw = [w for w in audio if t - 1 <= w["start"] < t + win + 1]
        if len(lw) >= 3 and len(aw) >= 3:
            out.append((t, sum(_partner(x, aw) is not None for x in lw) / len(lw)))
        t += win
    return out


def sync_check(audio: list[dict], lips: list[dict]) -> list[dict]:
    wins = agreement_windows(audio, lips)
    flags = []
    for i, (t0, _) in enumerate(wins):
        span = [(t, a) for t, a in wins[i:] if t < t0 + SYNC_SPAN]
        if len(span) < SYNC_MIN_WINDOWS:
            continue
        mean = sum(a for _, a in span) / len(span)
        if mean < SYNC_THRESHOLD:
            s, e = span[0][0], span[-1][0] + SYNC_WINDOW
            if flags and s <= flags[-1]["end"]:
                flags[-1]["end"] = e
                flags[-1]["agreement"] = min(flags[-1]["agreement"], mean)
            else:
                flags.append({"kind": "low_agreement", "start": s, "end": e, "agreement": mean})
    return flags
