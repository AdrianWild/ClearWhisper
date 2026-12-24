"""Assessment length and which review steps run.

A length of 0 means the whole file. The other lengths are seconds. When a
length is set, each stretch of footage is transcribed, translated into English
when that step is on, searched for faces, and lip-read before the next stretch.
Sound stretches overlap so a word that sits on a cut is still heard in full.

Sound, faces, lips, and translation can each be turned off. Lip reading needs
faces, so turning faces off also turns lips off. Translation needs the sound
transcript, so turning sound off also turns translation off. At least one of
sound and faces stays on.
"""
from __future__ import annotations

SECTION_LENGTHS = (0, 15, 30, 60, 120)
SOUND_OVERLAP = 1.5
# Older saves named a length for each assessment. A new save uses one length.
_OLD_KEYS = ("sound", "faces", "lips")
_STEP_KEYS = ("sound", "faces", "lips", "translate")


def clean_sections(raw) -> dict:
    """Return the shared length and which steps run. Missing steps stay on."""
    raw = raw or {}
    if "length" in raw:
        value = raw.get("length", 0)
        steps = {key: _clean_flag(raw.get(key, True), key) for key in _STEP_KEYS}
    elif _old_lengths(raw):
        # A page that still sends the three old lengths is accepted only when
        # they are the same length. Mixed lengths are no longer a setting.
        values = []
        for key in _OLD_KEYS:
            if key not in raw:
                continue
            values.append(_clean_length(raw.get(key), key))
        if len(set(values)) > 1:
            raise ValueError("section length must be one shared length")
        value = values[0] if values else 0
        steps = {key: True for key in _STEP_KEYS}
    else:
        value = 0
        steps = {key: _clean_flag(raw.get(key, True), key) for key in _STEP_KEYS}
    if not steps["faces"]:
        steps["lips"] = False
    if not steps["sound"]:
        steps["translate"] = False
    if not steps["sound"] and not steps["faces"]:
        raise ValueError("turn on sound or faces")
    return {"length": _clean_length(value, "section"), **steps}


def _old_lengths(raw) -> bool:
    """True when sound, faces, or lips still holds an old section length."""
    for key in _OLD_KEYS:
        if key not in raw or isinstance(raw.get(key), bool):
            continue
        try:
            number = int(raw.get(key))
        except (TypeError, ValueError):
            continue
        if number in SECTION_LENGTHS and number not in (0, 1):
            return True
    return False


def _clean_flag(value, label: str) -> bool:
    """One on/off step. Missing values stay on."""
    if isinstance(value, bool):
        return value
    if value in (0, 1, "0", "1"):
        return bool(int(value))
    if isinstance(value, str) and value.lower() in ("true", "false", "on", "off"):
        return value.lower() in ("true", "on")
    raise ValueError(f"{label} must be on or off")


def _clean_length(value, label: str) -> int:
    """One allowed length in seconds. 0 means the whole file."""
    try:
        value = int(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{label} length must be a number of seconds") from e
    if value not in SECTION_LENGTHS:
        raise ValueError(f"{label} length must be whole file, 15, 30, 60, or 120 seconds")
    return value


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
