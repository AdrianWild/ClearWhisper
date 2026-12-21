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


def norm(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'"))


def _mid(w):
    return (w["start"] + w["end"]) / 2


def _gain(ws):
    return sum(2 * w["confidence"] - 1 for w in ws)


def _partner(w, others):
    n = norm(w["word"])
    best = None
    for o in others:
        if norm(o["word"]) == n and abs(o["start"] - w["start"]) < PAIR_GAP:
            if best is None or abs(o["start"] - w["start"]) < abs(best["start"] - w["start"]):
                best = o
    return best


def fuse(audio: list[dict], lips: list[dict], regions: list[dict], **_ignored):
    """Return (words, mismatches)."""
    out = []
    for k, r in enumerate(regions):
        last = k == len(regions) - 1
        inside = (lambda w, r=r, last=last: r["start"] <= _mid(w) < r["end"] or (last and _mid(w) >= r["end"]))
        a = [w for w in audio if inside(w)]
        lw = [w for w in lips if inside(w)]
        use_lips = r["label"] in ("audio_poor", "no_audio") and lw and _gain(lw) > _gain(a)
        keep, other = (lw, a) if use_lips else (a, lw)
        for w in keep:
            w = dict(w)
            p = _partner(w, other)
            if p is not None:
                pa, pv = (p["confidence"], w["confidence"]) if use_lips else (w["confidence"], p["confidence"])
                w["confidence"] = min(CAP, 1 - (1 - pa) * (1 - pv))
                w["confidence_audio"], w["confidence_lips"] = pa, pv
                w["source"] = "both"
            out.append(w)
    words = sorted(out, key=lambda w: w["start"])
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
