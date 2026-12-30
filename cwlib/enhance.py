"""Optional noise removal before recognition (Phase 3 experiment).

Research (docs/PAPERS.md) found denoising often makes
Whisper-style recognisers worse, because it leaves artefacts the recogniser was
never trained on; mixing some of the original back in is a reported fix. These
methods exist so that can be measured on our data (tools/eval_enhancement.py).
"""
from __future__ import annotations

import numpy as np

from .asr import SR

METHODS = ["none", "noisereduce", "noisereduce_mix", "metricgan", "metricgan_mix"]
MIX_ORIGINAL = 0.3  # share of original audio mixed back into "_mix" variants

_metricgan_model = None


def _metricgan(audio: np.ndarray) -> np.ndarray:
    """Enhance the recording with the MetricGAN model."""
    global _metricgan_model
    import torch
    from speechbrain.inference.enhancement import SpectralMaskEnhancement

    # Load the enhancer once and reuse it.
    if _metricgan_model is None:
        _metricgan_model = SpectralMaskEnhancement.from_hparams(source="speechbrain/metricgan-plus-voicebank",
                                                               savedir="models/hf/metricgan-plus-voicebank",
                                                               run_opts={"device": "cpu"})
    pieces = []
    step = 30 * SR  # chunks keep memory bounded
    # Enhance the recording in 30-second pieces.
    for start in range(0, len(audio), step):
        piece = torch.from_numpy(audio[start:start + step]).float()[None]
        with torch.inference_mode():
            enhanced = _metricgan_model.enhance_batch(piece, lengths=torch.tensor([1.0]))
        pieces.append(enhanced[0].cpu().numpy()[: piece.shape[1]])
    return np.concatenate(pieces).astype(np.float32)


def _noisereduce(audio: np.ndarray) -> np.ndarray:
    """Reduce noise with the noise-reduction library."""
    import noisereduce as noise_reduce

    return noise_reduce.reduce_noise(y=audio, sr=SR, stationary=False).astype(np.float32)


def _match_level(enhanced: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Scale the enhanced recording back to the original loudness."""
    ratio = np.sqrt(np.mean(original ** 2) + 1e-12) / np.sqrt(np.mean(enhanced ** 2) + 1e-12)
    return enhanced * ratio


def enhance(audio: np.ndarray, method: str) -> np.ndarray:
    # The none method leaves the recording unchanged.
    """Return the recording after the chosen enhancement."""
    if method == "none":
        return audio
    base = method.removesuffix("_mix")
    enhanced = {"noisereduce": _noisereduce, "metricgan": _metricgan}[base](audio)
    enhanced = _match_level(enhanced, audio)
    # A mix method puts some of the original recording back.
    if method.endswith("_mix"):
        enhanced = (1 - MIX_ORIGINAL) * enhanced + MIX_ORIGINAL * audio
    return np.clip(enhanced, -1, 1).astype(np.float32)
