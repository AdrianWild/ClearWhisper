"""Combining audio words and lip-read words (Phase 6).

Words are dicts with word, start, end, confidence (0..1, calibrated) and source.

1. Source choice per stretch (quality regions from cwlib/quality.py). In stretches
   labelled audio_poor or no_audio that have lip words, the source with the larger
   expected net gain  sum(2*confidence - 1)  (expected right words minus expected
   wrong words) supplies the words. Everywhere else the sound's words are kept.
   Word-by-word swapping was tried first and helped much less (docs/checks/fusion_check.txt).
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


def _midpoint(word):
    """Middle of one word, in seconds."""
    return (word["start"] + word["end"]) / 2


def _gain(words):
    """Expected right words minus expected wrong words."""
    return sum(2 * word["confidence"] - 1 for word in words)


def _partner(word, others):
    """The other source's same word, if it starts within PAIR_GAP seconds."""
    wanted = norm(word["word"])
    best = None
    # The closest start within the pair gap is the partner.
    for other in others:
        same_word = norm(other["word"]) == wanted
        close_enough = abs(other["start"] - word["start"]) < PAIR_GAP
        if same_word and close_enough:
            closer = best is None or abs(other["start"] - word["start"]) < abs(best["start"] - word["start"])
            if closer:
                best = other
    return best


def fuse(audio: list[dict], lips: list[dict], regions: list[dict], **_ignored):
    """Return (combined words, mismatch flags). Poor-sound stretches may take the lip words."""
    combined = []
    # Each quality stretch chooses sound or lips, then marks words both sources produced.
    for index, region in enumerate(regions):
        last = index == len(regions) - 1
        # A word belongs to the region that contains its midpoint. The last region also keeps a word past its end.
        inside = (lambda word, region=region, last=last:
                  region["start"] <= _midpoint(word) < region["end"] or (last and _midpoint(word) >= region["end"]))
        audio_here = [word for word in audio if inside(word)]
        lips_here = [word for word in lips if inside(word)]
        use_lips = (region["label"] in ("audio_poor", "no_audio") and lips_here
                    and _gain(lips_here) > _gain(audio_here))
        keep, other = (lips_here, audio_here) if use_lips else (audio_here, lips_here)
        # Each kept word is copied, and marked "both" when the other source produced the same word.
        for word in keep:
            word = dict(word)
            partner = _partner(word, other)
            if partner is not None:
                # The sound confidence and the lip confidence are stored on their own fields.
                if use_lips:
                    audio_confidence, lip_confidence = partner["confidence"], word["confidence"]
                else:
                    audio_confidence, lip_confidence = word["confidence"], partner["confidence"]
                word["confidence"] = min(CAP, 1 - (1 - audio_confidence) * (1 - lip_confidence))
                word["confidence_audio"], word["confidence_lips"] = audio_confidence, lip_confidence
                word["source"] = "both"
            combined.append(word)
    words = sorted(combined, key=lambda word: word["start"])
    return words, sync_check(audio, lips)


def agreement_windows(audio: list[dict], lips: list[dict], window_seconds: float = SYNC_WINDOW):
    """[(window start, share of lip words the sound also produced)] for windows
    where both sources have at least 3 words."""
    # Agreement needs words from both sources.
    if not lips or not audio:
        return []
    end = max(word["end"] for word in lips)
    windows, window_start = [], 0.0
    # Each window covers the next window_seconds of lip words.
    while window_start < end:
        lips_here = [word for word in lips if window_start <= word["start"] < window_start + window_seconds]
        sound_here = [word for word in audio
                      if window_start - 1 <= word["start"] < window_start + window_seconds + 1]
        # A window is scored only when both sources have at least 3 words.
        if len(lips_here) >= 3 and len(sound_here) >= 3:
            matched = sum(_partner(lip_word, sound_here) is not None for lip_word in lips_here)
            windows.append((window_start, matched / len(lips_here)))
        window_start += window_seconds
    return windows


def sync_check(audio: list[dict], lips: list[dict]) -> list[dict]:
    """Spans where the lips and the sound agree too rarely, which can mean the picture and the sound do not match."""
    windows = agreement_windows(audio, lips)
    flags = []
    # Each scored window starts a span of up to SYNC_SPAN seconds.
    for index, (span_start, _share) in enumerate(windows):
        span = [(start, share) for start, share in windows[index:] if start < span_start + SYNC_SPAN]
        # A span with too few scored windows is not judged.
        if len(span) < SYNC_MIN_WINDOWS:
            continue
        mean = sum(share for _, share in span) / len(span)
        # A low mean agreement is reported, and a span that touches the previous flag extends it.
        if mean < SYNC_THRESHOLD:
            start, end = span[0][0], span[-1][0] + SYNC_WINDOW
            if flags and start <= flags[-1]["end"]:
                flags[-1]["end"] = end
                flags[-1]["agreement"] = min(flags[-1]["agreement"], mean)
            else:
                flags.append({"kind": "low_agreement", "start": start, "end": end, "agreement": mean})
    return flags
