"""Optional speech and audio-visual weights.

The default assessment stays on Whisper small and the shipped visual lip reader.
Advanced can choose a larger Whisper size, or turn the audio-visual model on.
"""
from __future__ import annotations

WHISPER_SIZES = ("small", "large-v3-turbo", "large-v3")
# Command-line sizes that already worked stay accepted when the window starts on one of them.
_ALSO = ("tiny", "base", "medium", "large-v2", "large")


def clean_weights(raw, current: str = "small") -> dict:
    """Return the Whisper size and whether the audio-visual model is on."""
    raw = raw or {}
    size = raw.get("whisper", current or "small")
    allowed = set(WHISPER_SIZES) | set(_ALSO) | {current or "small"}
    if size not in allowed:
        raise ValueError("whisper must be small, large-v3-turbo, or large-v3")
    av = raw.get("av", False)
    if isinstance(av, bool):
        on = av
    elif av in (0, 1, "0", "1"):
        on = bool(int(av))
    elif isinstance(av, str) and av.lower() in ("true", "false", "on", "off"):
        on = av.lower() in ("true", "on")
    else:
        raise ValueError("av must be on or off")
    return {"whisper": size, "av": on}
