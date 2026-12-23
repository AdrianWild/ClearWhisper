"""Cancel music, or background or atmosphere noise, when a reference recording is supplied.

The reference is a second file: the song or playback capture, or the background
or atmosphere noise recorded with the speech. The recording is aligned to that
file, the room path is estimated, and the matched sound is subtracted. A
reference that does not lock is left unused, and the original sound is kept.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .asr import SR, has_audio_stream, load_audio

# The raw waveform finds the lag. A steady hum can correlate with the wrong
# take, so the lock is accepted only when the pre-emphasized waveforms agree.
MIN_PEAK = 0.30
MIN_PRE_PEAK = 0.15


def load_reference(path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path} not found")
    if not has_audio_stream(path):
        raise ValueError(f"{path} has no sound to use as a reference")
    audio = load_audio(path)
    if audio is None or not len(audio):
        raise ValueError(f"{path} has no sound to use as a reference")
    return np.asarray(audio, dtype=np.float32)


def cancel_reference(mix: np.ndarray, reference: np.ndarray, kind: str | None = None) -> tuple[np.ndarray, dict]:
    """Align `reference` to `mix` and subtract it.

    Returns (audio, info). `audio` is the cancelled waveform when the lock
    succeeds, otherwise the original mix. `info` records the decision.
    """
    mix = np.asarray(mix, dtype=np.float32).reshape(-1)
    reference = np.asarray(reference, dtype=np.float32).reshape(-1)
    info = {
        "used": False,
        "kind": kind if kind in ("music", "noise") else _kind(reference),
        "lag_seconds": 0.0,
        "drift_ppm": 0.0,
        "correlation": 0.0,
        "reason": "",
    }
    if len(mix) < SR // 2 or len(reference) < SR // 4:
        info["reason"] = "The reference or the recording is too short to line up."
        return mix, info

    lag, peak, _prominence, how = _find_lag(mix, reference, "hvac" if info["kind"] == "noise" else info["kind"])
    pre_peak = _overlap_corr(_preemph(mix), _preemph(reference), lag)
    info["correlation"] = round(float(peak), 3)
    info["lag_seconds"] = round(lag / SR, 4)
    if peak < MIN_PEAK or pre_peak < MIN_PRE_PEAK:
        info["reason"] = (
            "The reference did not line up with this recording, so the original sound was kept."
        )
        return mix, info

    aligned, drift = _align(reference, len(mix), lag, mix)
    info["drift_ppm"] = round(float(drift), 2) if abs(drift) <= 2000 else 0.0
    cancelled = _subtract(mix, aligned)
    # A lock that leaves the recording louder is not a cancellation.
    if _rms(cancelled) > _rms(mix) * 1.05:
        info["reason"] = (
            "Cancelling the reference made the recording louder, so the original sound was kept."
        )
        return mix, info
    info["used"] = True
    label = "noise" if info["kind"] in ("noise", "hvac") else "music"
    info["reason"] = (
        f"Cancelled the {label} reference ({how} lock, correlation {info['correlation']:.2f})."
    )
    return cancelled.astype(np.float32), info


def apply_reference(mix: np.ndarray, path, kind: str | None = None) -> tuple[np.ndarray, dict]:
    ref = load_reference(path)
    audio, info = cancel_reference(mix, ref, kind=kind)
    info["reference"] = str(Path(path))
    return audio, info


def _kind(reference: np.ndarray) -> str:
    """Music changes from moment to moment. Background or atmosphere noise stays steadier."""
    hop, win = 160, 400
    if len(reference) < win * 4:
        return "music"
    frames = 1 + (len(reference) - win) // hop
    energy = np.empty(frames, dtype=np.float64)
    for i in range(frames):
        sl = reference[i * hop:i * hop + win]
        energy[i] = float(np.dot(sl, sl))
    energy = np.sqrt(energy + 1e-12)
    cv = float(np.std(energy) / (np.mean(energy) + 1e-9))
    # Spectral change: background noise holds its tone, music moves.
    # Frame-to-frame spectral flux on a short excerpt. Background noise holds its tone.
    flux = []
    prev = None
    excerpt = reference[: min(len(reference), SR * 6)]
    for i in range(0, len(excerpt) - win, hop):
        mag = np.abs(np.fft.rfft(excerpt[i:i + win] * np.hanning(win)))
        if prev is not None:
            flux.append(float(np.mean(np.maximum(mag - prev, 0.0))))
        prev = mag
    flux_cv = float(np.std(flux) / (np.mean(flux) + 1e-9)) if flux else 0.0
    if cv < 0.35 and flux_cv < 0.85:
        return "noise"
    return "music"


def _find_lag(mix: np.ndarray, reference: np.ndarray, kind: str) -> tuple[int, float, float, str]:
    """Return lag of the reference relative to the mix, peak, prominence, and method.

    Positive lag means the reference starts later than the recording, so the
    reference is shifted forward to meet the mix. Negative lag means the
    recording contains the reference after that many samples.
    """
    wave_lag, wave_peak, wave_prom = _xcorr_lag(mix, reference)
    candidates = [(lag, peak, "waveform") for lag, peak in _top_lags(mix, reference, wave_peak)]
    if kind != "hvac":
        env_lag, env_peak, _env_prom = _xcorr_lag(_envelope(mix), _envelope(reference))
        env_lag_samples = int(env_lag * 160)
        fine = _refine(mix, reference, env_lag_samples, 160)
        if fine is not None:
            env_lag_samples = fine
        candidates.append((env_lag_samples, _overlap_corr(mix, reference, env_lag_samples), "envelope"))
    # A repeating song can put a later repeat almost level with the true lag.
    # Prefer the lag that lines the reference up across the whole recording,
    # not only across the stretch where a repeat happens to overlap.
    best = None
    for lag, peak, how in candidates:
        lag = int(lag)
        aligned, _drift = _align(reference, len(mix), lag, mix, drift=False)
        full = _full_corr(mix, aligned)
        score = (full, float(peak))
        if best is None or score > best[0]:
            best = (score, lag, float(peak), how)
    _score, lag, peak, how = best
    return lag, peak, wave_prom, how


def _preemph(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if not len(x):
        return x
    return np.diff(x, prepend=x[:1]).astype(np.float32)


def _envelope(x: np.ndarray, hop: int = 160, win: int = 400) -> np.ndarray:
    if len(x) < win:
        return np.abs(x)
    n = 1 + (len(x) - win) // hop
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        sl = x[i * hop:i * hop + win]
        out[i] = float(np.sqrt(np.dot(sl, sl) / win))
    # Onset strength helps music; keep the level too so background noise still has a shape
    # when the compressor or fan changes.
    onset = np.maximum(np.diff(out, prepend=out[:1]), 0.0)
    return (out + onset).astype(np.float32)


def _xcorr_lag(a: np.ndarray, b: np.ndarray) -> tuple[int, float, float]:
    """Lag that shifts b onto a, plus overlap-normalized peak and prominence.

    A positive lag means the matching event is later in a than in b, so b is
    shifted right to line up with a.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 8 or len(b) < 8:
        return 0, 0.0, 1.0
    a = a - a.mean()
    b = b - b.mean()
    nfft = 1 << (len(a) + len(b) - 1).bit_length()
    raw = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
    corr = np.concatenate([raw[-(len(b) - 1):], raw[:len(a)]])
    lags = np.arange(-(len(b) - 1), len(a))
    # Normalize by the energy of the overlapping stretch, so a short edge
    # overlap cannot outrank a real lock.
    ea = np.concatenate([[0.0], np.cumsum(a * a)])
    eb = np.concatenate([[0.0], np.cumsum(b * b)])
    a0 = np.maximum(lags, 0)
    b0 = np.maximum(-lags, 0)
    overlap = np.minimum(len(a) - a0, len(b) - b0)
    min_overlap = max(8, min(len(a), len(b)) // 4)
    valid = overlap >= min_overlap
    energy_a = ea[np.clip(a0 + np.maximum(overlap, 0), 0, len(a))] - ea[np.clip(a0, 0, len(a))]
    energy_b = eb[np.clip(b0 + np.maximum(overlap, 0), 0, len(b))] - eb[np.clip(b0, 0, len(b))]
    denom = np.sqrt(np.maximum(energy_a, 0.0) * np.maximum(energy_b, 0.0)) + 1e-12
    scored = np.where(valid, np.abs(corr) / denom, 0.0)
    if not np.any(valid):
        return 0, 0.0, 1.0
    best = int(np.argmax(scored))
    peak = float(scored[best])
    guard = max(4, int(0.04 * len(a)) if len(a) < 2000 else int(0.05 * SR))
    masked = scored.copy()
    masked[max(0, best - guard):best + guard + 1] = 0.0
    second = float(masked.max()) if masked.size else 0.0
    prominence = peak / (second + 1e-6)
    return int(lags[best]), peak, prominence


def _top_lags(mix: np.ndarray, reference: np.ndarray, best_peak: float, limit: int = 6) -> list[tuple[int, float]]:
    """Strong waveform lags, including repeats that sit just under the best peak."""
    lags = []
    seen = []
    guard = int(0.05 * SR)
    scored_lags = _correlation_lags(mix, reference)
    for lag, peak in scored_lags:
        if peak < max(MIN_PEAK, best_peak - 0.08):
            break
        if any(abs(lag - prev) < guard for prev in seen):
            continue
        lags.append((lag, peak))
        seen.append(lag)
        if len(lags) >= limit:
            break
    return lags or [(0, 0.0)]


def _correlation_lags(a: np.ndarray, b: np.ndarray) -> list[tuple[int, float]]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    nfft = 1 << (len(a) + len(b) - 1).bit_length()
    raw = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
    corr = np.concatenate([raw[-(len(b) - 1):], raw[:len(a)]])
    lags = np.arange(-(len(b) - 1), len(a))
    ea = np.concatenate([[0.0], np.cumsum(a * a)])
    eb = np.concatenate([[0.0], np.cumsum(b * b)])
    a0 = np.maximum(lags, 0)
    b0 = np.maximum(-lags, 0)
    overlap = np.minimum(len(a) - a0, len(b) - b0)
    min_overlap = max(8, min(len(a), len(b)) // 4)
    energy_a = ea[np.clip(a0 + np.maximum(overlap, 0), 0, len(a))] - ea[np.clip(a0, 0, len(a))]
    energy_b = eb[np.clip(b0 + np.maximum(overlap, 0), 0, len(b))] - eb[np.clip(b0, 0, len(b))]
    denom = np.sqrt(np.maximum(energy_a, 0.0) * np.maximum(energy_b, 0.0)) + 1e-12
    scored = np.where(overlap >= min_overlap, np.abs(corr) / denom, 0.0)
    order = np.argsort(scored)[::-1]
    out = []
    for idx in order[:400]:
        if scored[idx] <= 0:
            break
        out.append((int(lags[idx]), float(scored[idx])))
    return out


def _overlap(na: int, nb: int, lag: int) -> int:
    # lag > 0: b is shifted right, so b[0] aligns with a[lag]
    a0 = max(0, lag)
    b0 = max(0, -lag)
    return max(0, min(na - a0, nb - b0))


def _refine(mix: np.ndarray, reference: np.ndarray, lag: int, radius: int) -> int | None:
    best_lag, best = lag, -1.0
    for cand in range(lag - radius, lag + radius + 1):
        score = _overlap_corr(mix, reference, cand)
        if score > best:
            best, best_lag = score, cand
    return best_lag if best > 0 else None


def _overlap_corr(mix: np.ndarray, reference: np.ndarray, lag: int) -> float:
    a0 = max(0, lag)
    b0 = max(0, -lag)
    n = _overlap(len(mix), len(reference), lag)
    if n < 32:
        return 0.0
    a = mix[a0:a0 + n].astype(np.float64)
    b = reference[b0:b0 + n].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(abs(np.dot(a, b)) / denom)


def _full_corr(mix: np.ndarray, aligned: np.ndarray) -> float:
    n = min(len(mix), len(aligned))
    a = mix[:n].astype(np.float64)
    b = aligned[:n].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(abs(np.dot(a, b)) / denom)


def _align(reference: np.ndarray, n_mix: int, lag: int, mix: np.ndarray, drift: bool = True) -> tuple[np.ndarray, float]:
    """Place the reference on the mix timeline and correct a steady clock drift."""
    drift_ppm = _drift_ppm(mix, reference, lag) if drift else 0.0
    ref = reference
    # A bad lag at one end of the file can invent an impossible drift. Keep
    # only a small clock difference, and leave the rest to the room filter.
    if 20 <= abs(drift_ppm) <= 2000:
        # Positive drift: the reference clock ran fast relative to the mix.
        ratio = 1.0 + drift_ppm * 1e-6
        n = max(1, int(round(len(ref) / ratio)))
        ref = np.interp(np.linspace(0, len(reference) - 1, n), np.arange(len(reference)), reference).astype(np.float32)
    out = np.zeros(n_mix, dtype=np.float32)
    # lag > 0 means the reference event is later in the mix, so shift ref right.
    src0 = max(0, -lag)
    dst0 = max(0, lag)
    n = min(len(ref) - src0, n_mix - dst0)
    if n > 0:
        out[dst0:dst0 + n] = ref[src0:src0 + n]
    return out, drift_ppm


def _drift_ppm(mix: np.ndarray, reference: np.ndarray, lag: int) -> float:
    """Compare lag in the first and last third. Short files skip this."""
    if len(mix) < SR * 20 or len(reference) < SR * 8:
        return 0.0
    span = SR * 4
    lags = []
    for start in (0, len(mix) - span):
        piece = mix[start:start + span]
        local, peak, _prom = _xcorr_lag(piece, reference)
        if peak < 0.20:
            return 0.0
        # Window lag is relative to the piece. Convert back to the full mix.
        lags.append((start, local + start))
    dt = (lags[1][0] - lags[0][0]) / SR
    if dt <= 0:
        return 0.0
    dl = lags[1][1] - lags[0][1]
    drift = float(dl / dt / SR * 1e6)
    if abs(drift) > 2000:
        return 0.0
    return drift


def _local_lag(piece: np.ndarray, reference: np.ndarray, guess: int, radius: int) -> int | None:
    best, best_lag = 0.0, None
    for lag in range(guess - radius, guess + radius + 1):
        # lag here is relative to the piece, same sign convention as _align.
        score = _overlap_corr(piece, reference, lag)
        if score > best:
            best, best_lag = score, lag
    if best_lag is None or best < 0.12:
        return None
    return best_lag


def _subtract(mix: np.ndarray, aligned_ref: np.ndarray) -> np.ndarray:
    """Estimate the room path from the aligned reference and subtract it."""
    n_fft, hop = 512, 128
    window = np.hanning(n_fft).astype(np.float64)
    mix_spec = _stft(mix, n_fft, hop, window)
    ref_spec = _stft(aligned_ref, n_fft, hop, window)
    frames = min(len(mix_spec), len(ref_spec))
    mix_spec, ref_spec = mix_spec[:frames], ref_spec[:frames]
    # Smooth the transfer function over time. Speech is poorly correlated with
    # the reference, so the average path follows the music or the background noise.
    pxy = np.zeros(mix_spec.shape[1], dtype=np.complex128)
    pxx = np.zeros(mix_spec.shape[1], dtype=np.float64)
    out = np.zeros_like(mix_spec)
    alpha = 0.85
    ref_power = np.mean(np.abs(ref_spec) ** 2, axis=1)
    floor = float(np.median(ref_power) * 0.15 + 1e-12)
    for i in range(frames):
        x = ref_spec[i]
        y = mix_spec[i]
        if ref_power[i] >= floor:
            pxy = alpha * pxy + (1 - alpha) * (y * np.conj(x))
            pxx = alpha * pxx + (1 - alpha) * (np.abs(x) ** 2)
        h = pxy / (pxx + 1e-8)
        # Keep the estimate from exploding on quiet reference bins.
        mag = np.abs(h)
        h = np.where(mag > 8.0, h * (8.0 / (mag + 1e-12)), h)
        echo = h * x
        # Do not subtract more than the mixture bin.
        scale = np.minimum(1.0, (np.abs(y) + 1e-8) / (np.abs(echo) + 1e-8))
        out[i] = y - echo * scale
    cancelled = _istft(out, n_fft, hop, window, len(mix))
    return cancelled


def _stft(x: np.ndarray, n_fft: int, hop: int, window: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n = 1 + (len(x) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n, n_fft), strides=(x.strides[0] * hop, x.strides[0])
    ).copy()
    return np.fft.rfft(frames * window, axis=1)


def _istft(spec: np.ndarray, n_fft: int, hop: int, window: np.ndarray, length: int) -> np.ndarray:
    frames = np.fft.irfft(spec, n=n_fft, axis=1) * window
    out = np.zeros(hop * (len(frames) - 1) + n_fft, dtype=np.float64)
    norm = np.zeros_like(out)
    win2 = window ** 2
    for i, frame in enumerate(frames):
        a = i * hop
        out[a:a + n_fft] += frame
        norm[a:a + n_fft] += win2
    out = out / np.maximum(norm, 1e-8)
    if len(out) < length:
        out = np.pad(out, (0, length - len(out)))
    return out[:length]


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-18))
