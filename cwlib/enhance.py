"""Optional noise removal before recognition (Phase 3 experiment).

Research (docs/notes/research/avsr_and_enhancement.md) found denoising often makes
Whisper-style recognisers worse, because it leaves artefacts the recogniser was
never trained on; mixing some of the original back in is a reported fix. These
methods exist so that can be measured on our data (tools/eval_enhancement.py).
"""
from __future__ import annotations

import numpy as np

from .asr import SR

METHODS = ["none", "noisereduce", "noisereduce_mix", "metricgan", "metricgan_mix"]
MIX_ORIGINAL = 0.3  # share of original audio mixed back into "_mix" variants

_mgan = None


def _metricgan(audio: np.ndarray) -> np.ndarray:
    global _mgan
    import torch
    from speechbrain.inference.enhancement import SpectralMaskEnhancement

    if _mgan is None:
        _mgan = SpectralMaskEnhancement.from_hparams(source="speechbrain/metricgan-plus-voicebank",
                                                     savedir="models/hf/metricgan-plus-voicebank",
                                                     run_opts={"device": "cpu"})
    out = []
    step = 30 * SR  # chunks keep memory bounded
    for s in range(0, len(audio), step):
        x = torch.from_numpy(audio[s:s + step]).float()[None]
        with torch.inference_mode():
            y = _mgan.enhance_batch(x, lengths=torch.tensor([1.0]))
        out.append(y[0].cpu().numpy()[: x.shape[1]])
    return np.concatenate(out).astype(np.float32)


def _noisereduce(audio: np.ndarray) -> np.ndarray:
    import noisereduce as nr

    return nr.reduce_noise(y=audio, sr=SR, stationary=False).astype(np.float32)


def _match_level(y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    r = np.sqrt(np.mean(ref ** 2) + 1e-12) / np.sqrt(np.mean(y ** 2) + 1e-12)
    return y * r


def enhance(audio: np.ndarray, method: str) -> np.ndarray:
    if method == "none":
        return audio
    base = method.removesuffix("_mix")
    y = {"noisereduce": _noisereduce, "metricgan": _metricgan}[base](audio)
    y = _match_level(y, audio)
    if method.endswith("_mix"):
        y = (1 - MIX_ORIGINAL) * y + MIX_ORIGINAL * audio
    return np.clip(y, -1, 1).astype(np.float32)
