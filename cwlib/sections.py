"""Section lengths for the review window.

A length of 0 means the whole file. The other lengths are seconds. Sound
sections overlap so a word that sits on a cut is still heard in full.
"""
from __future__ import annotations

SECTION_LENGTHS = (0, 15, 30, 60, 120)
SOUND_OVERLAP = 1.5
SECTION_KEYS = ("sound", "faces", "lips")


def clean_sections(raw) -> dict[str, int]:
    """Return sound, faces, and lips lengths. Missing keys stay whole-file."""
    raw = raw or {}
    out = {}
    for key in SECTION_KEYS:
        value = raw.get(key, 0)
        try:
            value = int(value)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{key} section length must be a number of seconds") from e
        if value not in SECTION_LENGTHS:
            raise ValueError(f"{key} section length must be whole file, 15, 30, 60, or 120 seconds")
        out[key] = value
    return out


def section_spans(duration: float, section_s: float) -> list[tuple[float, float]]:
    """Cover [0, duration] with spans of section_s seconds. 0 keeps one span."""
    duration = max(0.0, float(duration))
    if section_s <= 0 or duration <= section_s:
        return [(0.0, duration)]
    spans = []
    start = 0.0
    while start < duration - 1e-6:
        end = min(duration, start + float(section_s))
        spans.append((start, end))
        start = end
    return spans


def word_in_span(word: dict, start: float, end: float, last: bool) -> bool:
    """Keep a word when its midpoint falls in this span. The last span keeps the tail."""
    mid = 0.5 * (float(word["start"]) + float(word["end"]))
    if last:
        return mid + 1e-6 >= start
    return start - 1e-6 <= mid < end


def offset_times(items: list[dict], t0: float) -> list[dict]:
    """Shift start and end by t0 seconds, so a section's times sit on the whole file."""
    out = []
    for item in items:
        rec = dict(item)
        rec["start"] = float(item["start"]) + t0
        rec["end"] = float(item["end"]) + t0
        out.append(rec)
    return out


def clip_regions(regions: list[dict], start: float, end: float) -> list[dict]:
    """Keep the part of each region that falls inside [start, end]."""
    out = []
    for region in regions:
        a = max(float(region["start"]), start)
        b = min(float(region["end"]), end)
        if b - a > 1e-3:
            rec = dict(region)
            rec["start"] = round(a, 2)
            rec["end"] = round(b, 2)
            out.append(rec)
    return out


def merge_regions(regions: list[dict]) -> list[dict]:
    """Join touching regions that share a label."""
    if not regions:
        return []
    ordered = sorted(regions, key=lambda r: (r["start"], r["end"]))
    out = [dict(ordered[0])]
    for region in ordered[1:]:
        prev = out[-1]
        if region.get("label") == prev.get("label") and float(region["start"]) <= float(prev["end"]) + 0.05:
            prev["end"] = max(float(prev["end"]), float(region["end"]))
        else:
            out.append(dict(region))
    return out


def clock(seconds: float) -> str:
    """Minutes and seconds for a progress label, such as 1:05."""
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"
