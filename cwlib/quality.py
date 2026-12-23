"""Audio quality gate (Phase 3): label each stretch of the file by how usable the
sound is for transcription.

Labels:
  no_audio    the file has no sound track (whole file)
  no_speech   no speech detected and no words recognised
  audio_good  speech, and the recognised words are mostly trustworthy
  audio_poor  speech, but recognised words are unreliable, or speech was detected
              and nothing usable was recognised; a candidate for lip reading

Decision per 1-second window, then merged into regions.
"""
from __future__ import annotations

import numpy as np

from .asr import SR
from .confidence import frame_db

WINDOW = 1.0
GOOD_CONF = 0.75     # mean calibrated word confidence needed for audio_good
SPEECH_SHARE = 0.3   # share of a window the speech detector must flag to count as speech
# Quality uses no padding. Whisper's own detector uses 400 ms of padding, so the
# two passes are not the same and Whisper keeps its own call.
_SPEECH_CACHE: dict[tuple, list] = {}


def speech_timestamps(audio: np.ndarray) -> list:
    """Silero speech stretches used by the quality labels. The same waveform is scanned once."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    key = (len(audio), float(audio[0]) if len(audio) else 0.0, float(audio[-1]) if len(audio) else 0.0,
           float(np.sum(audio[:: max(1, len(audio) // 64)])) if len(audio) else 0.0)
    cached = _SPEECH_CACHE.get(key)
    if cached is not None:
        return cached
    stamps = get_speech_timestamps(audio, VadOptions(speech_pad_ms=0, min_silence_duration_ms=300))
    if len(_SPEECH_CACHE) > 8:
        _SPEECH_CACHE.clear()
    _SPEECH_CACHE[key] = stamps
    return stamps


def speech_mask(audio: np.ndarray) -> np.ndarray:
    """Per-window share of time the Silero speech detector marks as speech."""
    n_win = max(1, int(np.ceil(len(audio) / SR / WINDOW)))
    share = np.zeros(n_win)
    for ts in speech_timestamps(audio):
        s, e = ts["start"] / SR, ts["end"] / SR
        for k in range(int(s // WINDOW), min(n_win, int(np.ceil(e / WINDOW)))):
            share[k] += max(0.0, min(e, (k + 1) * WINDOW) - max(s, k * WINDOW)) / WINDOW
    return np.clip(share, 0, 1)


def assess(audio: np.ndarray | None, duration: float, words: list[dict]) -> list[dict]:
    """words: dicts with start, end and 'conf' (calibrated 0..1). Returns merged regions."""
    if audio is None:
        return [{"start": 0.0, "end": round(duration, 2), "label": "no_audio"}]
    n_win = max(1, int(np.ceil(len(audio) / SR / WINDOW)))
    speech = speech_mask(audio)
    db = frame_db(audio)
    floor = float(np.percentile(db, 10))
    per = [[] for _ in range(n_win)]
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        k = min(n_win - 1, int(mid // WINDOW))
        per[k].append(w["conf"])

    wins = []
    for k in range(n_win):
        a, b = int(k * WINDOW * 100), int((k + 1) * WINDOW * 100)  # frame_db hop is 10 ms
        snr = float(np.percentile(db[a:b], 90)) - floor if a < len(db) else 0.0
        confs = per[k]
        is_speech = speech[k] >= SPEECH_SHARE
        if not confs and not is_speech:
            label = "no_speech"
        elif confs and np.mean(confs) >= GOOD_CONF:
            label = "audio_good"
        else:
            label = "audio_poor"
        wins.append({"start": k * WINDOW, "end": min((k + 1) * WINDOW, len(audio) / SR), "label": label,
                     "speech": float(speech[k]), "snr_db": snr,
                     "conf": float(np.mean(confs)) if confs else None, "n_words": len(confs)})

    regions = []
    for w in wins:
        if regions and regions[-1]["label"] == w["label"]:
            r = regions[-1]
            r["end"] = w["end"]
            r["_w"].append(w)
        else:
            regions.append({"start": w["start"], "end": w["end"], "label": w["label"], "_w": [w]})
    out = []
    for r in regions:
        ws = r.pop("_w")
        confs = [w["conf"] for w in ws if w["conf"] is not None]
        out.append({"start": round(r["start"], 2), "end": round(r["end"], 2), "label": r["label"],
                    "speech_share": round(float(np.mean([w["speech"] for w in ws])), 2),
                    "snr_db": round(float(np.mean([w["snr_db"] for w in ws])), 1),
                    "mean_confidence": round(float(np.mean(confs)) * 100, 1) if confs else None,
                    "n_words": int(sum(w["n_words"] for w in ws))})
    return out
