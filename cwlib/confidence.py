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


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def frame_db(audio: np.ndarray) -> np.ndarray:
    if len(audio) < FRAME:
        audio = np.pad(audio, (0, FRAME - len(audio)))
    n = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    e = np.mean(audio[idx] ** 2, axis=1)
    return 10 * np.log10(e + 1e-10)


def word_features(segments: list[dict], audio: np.ndarray) -> list[list[float]]:
    """One feature row per word, in transcript order."""
    db = frame_db(audio)
    floor = float(np.percentile(db, 10))
    clip_snr = float(np.percentile(db, 90)) - floor
    words = [(s, w) for s in segments for w in s["words"]]
    rows = []
    for i, (s, w) in enumerate(words):
        a = int(w["start"] * SR / HOP)
        b = max(a + 1, int(w["end"] * SR / HOP))
        seg_db = db[a:b] if a < len(db) else db[-1:]
        word_snr = float(np.percentile(seg_db, 90)) - floor if len(seg_db) else 0.0
        nbrs = [words[j][1]["probability"] for j in (i - 1, i + 1) if 0 <= j < len(words)]
        lp = _logit(w["probability"])
        rows.append([
            lp,
            _logit(min(nbrs)) if nbrs else lp,
            s["avg_logprob"],
            s["no_speech_prob"],
            s["compression_ratio"],
            math.log(max(w["end"] - w["start"], 0.01)),
            word_snr,
            clip_snr,
            lp * min(max(word_snr, 0.0), 40.0) / 20.0,
            float(len(w["word"])),
        ])
    return rows


class ConfidenceModel:
    """Logistic regression on standardised features, stored as JSON."""

    def __init__(self, mean, std, coef, intercept, meta=None, features=None):
        self.features = list(features or FEATURES)
        self.mean, self.std = np.asarray(mean), np.asarray(std)
        self.coef, self.intercept = np.asarray(coef), float(intercept)
        self.meta = meta or {}

    def predict(self, rows) -> np.ndarray:
        X = (np.asarray(rows, dtype=float) - self.mean) / self.std
        return 1 / (1 + np.exp(-(X @ self.coef + self.intercept)))

    @classmethod
    def fit(cls, X, y, l2: float = 1.0, iters: int = 200, meta=None, features=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        mean, std = X.mean(0), X.std(0) + 1e-9
        Z = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
        w = np.zeros(Z.shape[1])
        reg = l2 * np.eye(Z.shape[1])
        reg[-1, -1] = 0
        for _ in range(iters):
            q = 1 / (1 + np.exp(-(Z @ w)))
            g = Z.T @ (q - y) + reg @ w
            H = (Z * (q * (1 - q))[:, None]).T @ Z + reg
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-9:
                break
        return cls(mean, std, w[:-1], w[-1], meta, features)

    def save(self, path: Path):
        path.write_text(json.dumps({"type": "logreg", "features": self.features, "mean": self.mean.tolist(),
                                    "std": self.std.tolist(), "coef": self.coef.tolist(),
                                    "intercept": self.intercept, "meta": self.meta}, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path, features=None):
        d = json.loads(Path(path).read_text())
        expected = list(features or FEATURES)
        if d.get("features") != expected:
            raise ValueError(f"{path} was fitted with different features; refit it")
        return cls(d["mean"], d["std"], d["coef"], d["intercept"], d.get("meta"), expected)
