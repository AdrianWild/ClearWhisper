"""Word confidence: per-word features and a calibrated model that turns them into
"chance this word is right".

Why features: the raw Whisper word probability is underconfident on clean speech
and overconfident in heavy noise (docs/checks/baseline_real_confidence.txt). A single
correction curve can't fix both directions, so the model also sees how loud the
word was compared with the background, and segment-level signals.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .asr import SR

FRAME = 400  # 25 ms
HOP = 160    # 10 ms

FEATURES = [
    "logit_p",          # raw word probability, logit
    "logit_p_nbr_min",  # lowest neighbouring word probability (logit)
    "seg_avg_logprob",
    "seg_no_speech",
    "seg_compression",
    "log_dur",
    "word_snr",         # word energy above the clip's noise floor, dB
    "clip_snr",         # loud speech vs noise floor for the whole clip, dB
    "logit_x_snr",      # interaction: lets the model trust probabilities more when the word is clear
    "n_chars",
]


def _logit(probability: float) -> float:
    """Log-odds of a probability, kept away from 0 and 1."""
    probability = min(max(probability, 1e-4), 1 - 1e-4)
    return math.log(probability / (1 - probability))


def frame_db(audio: np.ndarray) -> np.ndarray:
    """Loudness of each 25 ms frame, in decibels, with a 10 ms hop."""
    # A clip shorter than one frame is padded so one frame can be measured.
    if len(audio) < FRAME:
        audio = np.pad(audio, (0, FRAME - len(audio)))
    frame_count = 1 + (len(audio) - FRAME) // HOP
    indexes = np.arange(FRAME)[None, :] + HOP * np.arange(frame_count)[:, None]
    energy = np.mean(audio[indexes] ** 2, axis=1)
    return 10 * np.log10(energy + 1e-10)


def word_features(segments: list[dict], audio: np.ndarray) -> list[list[float]]:
    """One feature row per word, in transcript order."""
    decibels = frame_db(audio)
    floor = float(np.percentile(decibels, 10))
    clip_snr = float(np.percentile(decibels, 90)) - floor
    words = [(segment, word) for segment in segments for word in segment["words"]]
    rows = []
    # Each word gets one feature row from its own probability, its neighbours, and its loudness.
    for index, (segment, word) in enumerate(words):
        frame_start = int(word["start"] * SR / HOP)
        frame_end = max(frame_start + 1, int(word["end"] * SR / HOP))
        word_decibels = decibels[frame_start:frame_end] if frame_start < len(decibels) else decibels[-1:]
        word_snr = float(np.percentile(word_decibels, 90)) - floor if len(word_decibels) else 0.0
        neighbour_probabilities = [words[neighbour][1]["probability"]
                                   for neighbour in (index - 1, index + 1) if 0 <= neighbour < len(words)]
        logit = _logit(word["probability"])
        rows.append([
            logit,
            _logit(min(neighbour_probabilities)) if neighbour_probabilities else logit,
            segment["avg_logprob"],
            segment["no_speech_prob"],
            segment["compression_ratio"],
            math.log(max(word["end"] - word["start"], 0.01)),
            word_snr,
            clip_snr,
            logit * min(max(word_snr, 0.0), 40.0) / 20.0,
            float(len(word["word"])),
        ])
    return rows


class ConfidenceModel:
    """Logistic regression on standardised features, stored as JSON."""

    def __init__(self, mean, std, coef, intercept, meta=None, features=None):
        """Store the fitted mean, spread, weights, and feature names."""
        self.features = list(features or FEATURES)
        self.mean, self.std = np.asarray(mean), np.asarray(std)
        self.coef, self.intercept = np.asarray(coef), float(intercept)
        self.meta = meta or {}

    def predict(self, rows) -> np.ndarray:
        """Return a confidence for each feature row."""
        standardised = (np.asarray(rows, dtype=float) - self.mean) / self.std
        return 1 / (1 + np.exp(-(standardised @ self.coef + self.intercept)))

    @classmethod
    def fit(cls, features_rows, labels, l2: float = 1.0, iterations: int = 200, meta=None, features=None):
        """Fit the logistic model. The intercept is not regularised."""
        features_rows = np.asarray(features_rows, dtype=float)
        labels = np.asarray(labels, dtype=float)
        mean, std = features_rows.mean(0), features_rows.std(0) + 1e-9
        design = np.hstack([(features_rows - mean) / std, np.ones((len(features_rows), 1))])
        weights = np.zeros(design.shape[1])
        regulariser = l2 * np.eye(design.shape[1])
        regulariser[-1, -1] = 0
        # Newton steps stop early when the weights barely move.
        for _iteration in range(iterations):
            predicted = 1 / (1 + np.exp(-(design @ weights)))
            gradient = design.T @ (predicted - labels) + regulariser @ weights
            hessian = (design * (predicted * (1 - predicted))[:, None]).T @ design + regulariser
            step = np.linalg.solve(hessian, gradient)
            weights -= step
            if np.abs(step).max() < 1e-9:
                break
        return cls(mean, std, weights[:-1], weights[-1], meta, features)

    def save(self, path: Path):
        """Write the fitted model to a JSON file."""
        path.write_text(json.dumps({"type": "logreg", "features": self.features, "mean": self.mean.tolist(),
                                    "std": self.std.tolist(), "coef": self.coef.tolist(),
                                    "intercept": self.intercept, "meta": self.meta}, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path, features=None):
        """Read a fitted model, and refuse a file fitted on other features."""
        saved = json.loads(Path(path).read_text())
        expected = list(features or FEATURES)
        # A file fitted on other features cannot score these words.
        if saved.get("features") != expected:
            raise ValueError(f"{path} was fitted with different features; refit it")
        return cls(saved["mean"], saved["std"], saved["coef"], saved["intercept"], saved.get("meta"), expected)
