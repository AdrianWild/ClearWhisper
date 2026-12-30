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
    window_count = max(1, int(np.ceil(len(audio) / SR / WINDOW)))
    share = np.zeros(window_count)
    # Each speech stretch adds its overlap to the windows it covers.
    for stretch in speech_timestamps(audio):
        stretch_start = stretch["start"] / SR
        stretch_end = stretch["end"] / SR
        first_window = int(stretch_start // WINDOW)
        last_window = min(window_count, int(np.ceil(stretch_end / WINDOW)))
        # Each window the stretch touches gets the share of that window the stretch covers.
        for window_index in range(first_window, last_window):
            overlap = (min(stretch_end, (window_index + 1) * WINDOW)
                       - max(stretch_start, window_index * WINDOW))
            share[window_index] += overlap / WINDOW
    return np.clip(share, 0, 1)


def assess(audio: np.ndarray | None, duration: float, words: list[dict]) -> list[dict]:
    """words: dicts with start, end and 'conf' (calibrated 0..1). Returns merged regions."""
    # A file with no sound is one no_audio stretch.
    if audio is None:
        return [{"start": 0.0, "end": round(duration, 2), "label": "no_audio"}]
    window_count = max(1, int(np.ceil(len(audio) / SR / WINDOW)))
    speech = speech_mask(audio)
    decibels = frame_db(audio)
    floor = float(np.percentile(decibels, 10))
    confidences = [[] for _window in range(window_count)]
    # Each word's confidence is filed under the window that holds the word's midpoint.
    for word in words:
        midpoint = (word["start"] + word["end"]) / 2
        window_index = min(window_count - 1, int(midpoint // WINDOW))
        confidences[window_index].append(word["conf"])

    windows = []
    # Each one-second window is labelled from its speech share and its word confidence.
    for window_index in range(window_count):
        frame_start = int(window_index * WINDOW * 100)
        frame_end = int((window_index + 1) * WINDOW * 100)  # frame_db hop is 10 ms
        snr = (float(np.percentile(decibels[frame_start:frame_end], 90)) - floor
               if frame_start < len(decibels) else 0.0)
        window_confidences = confidences[window_index]
        is_speech = speech[window_index] >= SPEECH_SHARE
        # No words and no speech is silence. Confident words are good. Everything else is poor.
        if not window_confidences and not is_speech:
            label = "no_speech"
        elif window_confidences and np.mean(window_confidences) >= GOOD_CONF:
            label = "audio_good"
        else:
            label = "audio_poor"
        windows.append({"start": window_index * WINDOW,
                        "end": min((window_index + 1) * WINDOW, len(audio) / SR),
                        "label": label, "speech": float(speech[window_index]), "snr_db": snr,
                        "conf": float(np.mean(window_confidences)) if window_confidences else None,
                        "n_words": len(window_confidences)})

    regions = []
    # Neighbouring windows with the same label are joined into one stretch.
    for window in windows:
        if regions and regions[-1]["label"] == window["label"]:
            region = regions[-1]
            region["end"] = window["end"]
            region["_windows"].append(window)
        else:
            regions.append({"start": window["start"], "end": window["end"], "label": window["label"],
                            "_windows": [window]})
    merged = []
    # Each joined stretch reports the mean speech share, the mean signal level, and the word count.
    for region in regions:
        region_windows = region.pop("_windows")
        region_confidences = [window["conf"] for window in region_windows if window["conf"] is not None]
        merged.append({"start": round(region["start"], 2), "end": round(region["end"], 2), "label": region["label"],
                       "speech_share": round(float(np.mean([window["speech"] for window in region_windows])), 2),
                       "snr_db": round(float(np.mean([window["snr_db"] for window in region_windows])), 1),
                       "mean_confidence": (round(float(np.mean(region_confidences)) * 100, 1)
                                           if region_confidences else None),
                       "n_words": int(sum(window["n_words"] for window in region_windows))})
    return merged
