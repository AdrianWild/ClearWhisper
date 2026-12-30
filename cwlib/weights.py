"""Optional speech and lip-reading weights.

The default assessment stays on Whisper small and the shipped visual lip reader.
Advanced can choose a larger Whisper size, another English lip reader, or an
audio-visual reader. Each choice has a short description of the job it is for.
"""
from __future__ import annotations

WHISPER_SIZES = ("small", "large-v3-turbo", "large-v3")
# Command-line sizes that already worked stay accepted when the window starts on one of them.
_ALSO = ("tiny", "base", "medium", "large-v2", "large")

LIP_READERS = ("auto_avsr", "usr2_huge")
AV_READERS = ("off", "auto_avsr", "usr2_huge", "avhubert")

DESCRIPTIONS = {
    "whisper": {
        "small": "Default speech model for ordinary transcription.",
        "large-v3-turbo": "Cleaner meeting audio.",
        "large-v3": "Poor room-microphone audio.",
        "tiny": "A smaller speech model already chosen on the command line.",
        "base": "A smaller speech model already chosen on the command line.",
        "medium": "A speech model already chosen on the command line.",
        "large-v2": "A speech model already chosen on the command line.",
        "large": "A speech model already chosen on the command line.",
    },
    "lips": {
        "auto_avsr": "Default lip reading.",
        "usr2_huge": "Clearer faces, when the mouth is easy to see.",
    },
    "av": {
        "off": "Read lips without using the sound.",
        "auto_avsr": "Lips together with usable sound.",
        "usr2_huge": "Clean speech with a clear face.",
        "avhubert": "Heavy background babble.",
    },
}


def describe(kind: str, name: str) -> str:
    """Return the job description for one weight choice."""
    return DESCRIPTIONS.get(kind, {}).get(name, "")


def _flag(value, default: bool = False) -> bool:
    # A missing value keeps the default.
    """Return the on or off value, or the default when the value is missing."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    # 0 and 1, as numbers or text, are accepted.
    if value in (0, 1, "0", "1"):
        return bool(int(value))
    # The words true, false, on, and off are accepted.
    if isinstance(value, str) and value.lower() in ("true", "false", "on", "off"):
        return value.lower() in ("true", "on")
    raise ValueError("av must be on or off")


def clean_weights(raw, current: str = "small") -> dict:
    """Return the speech model, lip reader, and audio-visual reader."""
    raw = raw or {}
    size = raw.get("whisper", current or "small")
    allowed = set(WHISPER_SIZES) | set(_ALSO) | {current or "small"}
    # Reject a speech model that is not one of the offered sizes.
    if size not in allowed:
        raise ValueError("whisper must be small, large-v3-turbo, or large-v3")

    lips = raw.get("lip_reader", "auto_avsr")
    # Reject a lip reader that is not one of the offered readers.
    if lips not in LIP_READERS:
        raise ValueError("lip reader must be auto_avsr or usr2_huge")

    # A named audio-visual reader wins over the older on/off flag.
    if "av_model" in raw and raw.get("av_model") not in (None, ""):
        av_model = raw.get("av_model")
        if av_model not in AV_READERS:
            raise ValueError("av_model must be off, auto_avsr, usr2_huge, or avhubert")
    else:
        av_model = "auto_avsr" if _flag(raw.get("av", False)) else "off"

    return {
        "whisper": size,
        "lips": lips,
        "av": av_model != "off",
        "av_model": av_model,
    }
