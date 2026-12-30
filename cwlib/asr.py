"""Audio speech recognition with faster-whisper, returning words plus the extra
per-segment signals the confidence model uses."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 16000


def has_audio_stream(path) -> bool:
    """True when the file has a sound track."""
    import av

    with av.open(str(path)) as container:
        return any(stream.type == "audio" for stream in container.streams)


def load_audio(path) -> np.ndarray:
    """Decode the file to mono float32 at 16 kHz, the rate Whisper and the aligner use."""
    from faster_whisper.audio import decode_audio

    return decode_audio(str(path), sampling_rate=SR)


def load_model(model_size: str = "small", device: str = "cpu", compute_type: str = "int8"):
    """Load faster-whisper. On Linux this uses one CPU thread so the words stay the same from run to run."""
    import logging

    import ctranslate2
    from faster_whisper import WhisperModel

    ctranslate2.set_log_level(logging.ERROR)

    # On the Linux machine used for this check, int8 decoding changed the
    # words from run to run when the library chose its own thread count,
    # and again with 2 or 4 threads. One thread returned the same words.
    # macOS keeps the library default, which is the setting the published
    # measurements used.
    import sys

    cpu_threads = 1 if sys.platform.startswith("linux") else 0
    return WhisperModel(
        model_size, device=device, compute_type=compute_type, cpu_threads=cpu_threads
    )


def transcribe(
    model,
    audio: np.ndarray,
    language: str | None = None,
    vad_pad_ms: int = 400,
    progress=None,
    temperature=None,
    compression_ratio_threshold=None,
):
    """Return (segments, info). Each segment: start, end, text, avg_logprob, no_speech_prob,
    compression_ratio, words[{word, start, end, probability}].

    progress, if given, is called with a fraction from 0 to 1 as each segment finishes.
    The fraction is that segment's end time divided by the length of the sound.
    """
    options = {}
    if temperature is not None:
        # A fallback temperature samples, and the transcript can change from
        # one run of the same file to the next.
        options["temperature"] = temperature
    if compression_ratio_threshold is not None:
        # False turns the check off. A number replaces the library default.
        options["compression_ratio_threshold"] = (
            None if compression_ratio_threshold is False else compression_ratio_threshold
        )
    segments, info = model.transcribe(
        audio,
        language=language,
        word_timestamps=True,
        vad_filter=True,  # Silero VAD: skips silence, reduces hallucinated words
        vad_parameters={"speech_pad_ms": vad_pad_ms},
        **options,
    )
    duration = max(len(audio) / SR, 1e-6)
    if progress:
        progress(0.0)
    finished = []
    # Each finished segment is copied into a plain record, and progress follows its end time.
    for segment in segments:
        finished.append({
            "start": segment.start, "end": segment.end, "text": segment.text.strip(),
            "avg_logprob": segment.avg_logprob, "no_speech_prob": segment.no_speech_prob,
            "compression_ratio": segment.compression_ratio,
            "words": [{"word": word.word.strip(), "start": word.start, "end": word.end,
                       "probability": word.probability}
                      for word in (segment.words or [])],
        })
        if progress:
            progress(min(1.0, float(segment.end) / duration))
    if progress:
        progress(1.0)
    return finished, info


def transcribe_words(model, path, language: str | None = None):
    """Backward-compatible helper: transcribe a file."""
    return transcribe(model, load_audio(path) if isinstance(path, (str, Path)) else path, language)
