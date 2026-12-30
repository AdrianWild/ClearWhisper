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
    """Load the reference recording, and refuse a file with no sound."""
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
        "kind": kind if kind in ("music", "noise") else _reference_kind(reference),
        "lag_seconds": 0.0,
        "drift_ppm": 0.0,
        "correlation": 0.0,
        "reason": "",
    }
    # A recording shorter than half a second, or a reference shorter than a
    # quarter second, does not have enough overlap to find a lag.
    if len(mix) < SR // 2 or len(reference) < SR // 4:
        info["reason"] = "The reference or the recording is too short to line up."
        return mix, info

    lag, peak, _prominence, how = _find_lag(
        mix, reference, "hvac" if info["kind"] == "noise" else info["kind"]
    )
    pre_peak = _overlap_correlation(_preemphasize(mix), _preemphasize(reference), lag)
    info["correlation"] = round(float(peak), 3)
    info["lag_seconds"] = round(lag / SR, 4)
    # Reject the lock when either the raw waveform or the pre-emphasized
    # waveform fails to agree with the reference.
    if peak < MIN_PEAK or pre_peak < MIN_PRE_PEAK:
        info["reason"] = (
            "The reference did not line up with this recording, so the original sound was kept."
        )
        return mix, info

    aligned, drift = _align(reference, len(mix), lag, mix)
    info["drift_ppm"] = round(float(drift), 2) if abs(drift) <= 2000 else 0.0
    cancelled = _subtract(mix, aligned)
    # A lock that leaves the recording louder is not a cancellation.
    if _root_mean_square(cancelled) > _root_mean_square(mix) * 1.05:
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
    """Load the reference file and cancel it from the mix."""
    reference = load_reference(path)
    audio, info = cancel_reference(mix, reference, kind=kind)
    info["reference"] = str(Path(path))
    return audio, info


def _reference_kind(reference: np.ndarray) -> str:
    """Music changes from moment to moment. Background or atmosphere noise stays steadier."""
    hop, window = 160, 400
    # A reference shorter than four windows is treated as music, the usual case.
    if len(reference) < window * 4:
        return "music"
    frame_count = 1 + (len(reference) - window) // hop
    energy = np.empty(frame_count, dtype=np.float64)
    # Measure the energy of each short window, so a steady level can be told
    # from a level that rises and falls.
    for frame_index in range(frame_count):
        window_samples = reference[frame_index * hop:frame_index * hop + window]
        energy[frame_index] = float(np.dot(window_samples, window_samples))
    energy = np.sqrt(energy + 1e-12)
    energy_variation = float(np.std(energy) / (np.mean(energy) + 1e-9))
    # Frame-to-frame spectral flux on a short excerpt. Background noise holds its tone.
    flux = []
    previous_magnitude = None
    excerpt = reference[: min(len(reference), SR * 6)]
    # Compare each short window of the reference with the window before it.
    for start in range(0, len(excerpt) - window, hop):
        magnitude = np.abs(np.fft.rfft(excerpt[start:start + window] * np.hanning(window)))
        # The first window has no previous spectrum to compare with.
        if previous_magnitude is not None:
            flux.append(float(np.mean(np.maximum(magnitude - previous_magnitude, 0.0))))
        previous_magnitude = magnitude
    flux_variation = float(np.std(flux) / (np.mean(flux) + 1e-9)) if flux else 0.0
    # Both the level and the spectrum stay steady, so this reference is noise.
    if energy_variation < 0.35 and flux_variation < 0.85:
        return "noise"
    return "music"


def _find_lag(mix: np.ndarray, reference: np.ndarray, kind: str) -> tuple[int, float, float, str]:
    """Return lag of the reference relative to the mix, peak, prominence, and method.

    Positive lag means the reference starts later than the recording, so the
    reference is shifted forward to meet the mix. Negative lag means the
    recording contains the reference after that many samples.
    """
    # The waveform correlation is the same for the best lag and for the repeat
    # lags, so compute it once and read both answers from that one result.
    wave_lags, wave_scores, wave_overlap, wave_min_overlap = _scored_correlation(mix, reference)
    wave_lag, wave_peak, wave_prominence = _best_scored_lag(
        wave_lags, wave_scores, wave_overlap, wave_min_overlap, len(mix), len(reference)
    )
    candidates = [
        (lag, peak, "waveform")
        for lag, peak in _top_lags(
            _ranked_lags(wave_lags, wave_scores, wave_overlap, wave_min_overlap), wave_peak
        )
    ]
    # Background noise has no musical envelope to follow, so the envelope lag
    # is used only for music.
    if kind != "hvac":
        envelope_lag, _envelope_peak, _envelope_prominence = _cross_correlation_lag(
            _envelope(mix), _envelope(reference)
        )
        envelope_lag_samples = int(envelope_lag * 160)
        refined_lag = _refine(mix, reference, envelope_lag_samples, 160)
        # Keep the envelope lag when the nearby search finds no positive score.
        if refined_lag is not None:
            envelope_lag_samples = refined_lag
        candidates.append((
            envelope_lag_samples,
            _overlap_correlation(mix, reference, envelope_lag_samples),
            "envelope",
        ))
    # A repeating song can put a later repeat almost level with the true lag.
    # Prefer the lag that lines the reference up across the whole recording,
    # not only across the stretch where a repeat happens to overlap.
    best = None
    # Score each candidate lag across the whole recording.
    for lag, peak, how in candidates:
        lag = int(lag)
        aligned, _drift = _align(reference, len(mix), lag, mix, drift=False)
        full = _full_correlation(mix, aligned)
        score = (full, float(peak))
        # The first candidate wins a tie, because a later equal score is not greater.
        if best is None or score > best[0]:
            best = (score, lag, float(peak), how)
    _score, lag, peak, how = best
    return lag, peak, wave_prominence, how


def _preemphasize(samples: np.ndarray) -> np.ndarray:
    """Emphasize the changes between neighbouring samples."""
    samples = np.asarray(samples, dtype=np.float32)
    # An empty waveform has no sample to emphasize.
    if not len(samples):
        return samples
    return np.diff(samples, prepend=samples[:1]).astype(np.float32)


def _envelope(samples: np.ndarray, hop: int = 160, window: int = 400) -> np.ndarray:
    # A clip shorter than one window has no frame level, so use the absolute samples.
    """Return the level and onset of each short window."""
    if len(samples) < window:
        return np.abs(samples)
    frame_count = 1 + (len(samples) - window) // hop
    levels = np.empty(frame_count, dtype=np.float32)
    # Each frame's level is the root-mean-square of that window.
    for frame_index in range(frame_count):
        window_samples = samples[frame_index * hop:frame_index * hop + window]
        levels[frame_index] = float(np.sqrt(np.dot(window_samples, window_samples) / window))
    # Onset strength helps music; keep the level too so background noise still has a shape
    # when the compressor or fan changes.
    onset = np.maximum(np.diff(levels, prepend=levels[:1]), 0.0)
    return (levels + onset).astype(np.float32)


def _scored_correlation(first: np.ndarray, second: np.ndarray):
    """Overlap-normalized correlation of `second` against `first`, for every lag.

    A positive lag means the matching event is later in `first` than in
    `second`, so `second` is shifted right to line up with `first`.
    """
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first = first - first.mean()
    second = second - second.mean()
    fft_length = 1 << (len(first) + len(second) - 1).bit_length()
    raw = np.fft.irfft(np.fft.rfft(first, fft_length) * np.conj(np.fft.rfft(second, fft_length)), fft_length)
    correlation = np.concatenate([raw[-(len(second) - 1):], raw[:len(first)]])
    lags = np.arange(-(len(second) - 1), len(first))
    # Normalize by the energy of the overlapping stretch, so a short edge
    # overlap cannot outrank a real lock.
    energy_first = np.concatenate([[0.0], np.cumsum(first * first)])
    energy_second = np.concatenate([[0.0], np.cumsum(second * second)])
    first_start = np.maximum(lags, 0)
    second_start = np.maximum(-lags, 0)
    overlap = np.minimum(len(first) - first_start, len(second) - second_start)
    min_overlap = max(8, min(len(first), len(second)) // 4)
    energy_overlap_first = (
        energy_first[np.clip(first_start + np.maximum(overlap, 0), 0, len(first))]
        - energy_first[np.clip(first_start, 0, len(first))]
    )
    energy_overlap_second = (
        energy_second[np.clip(second_start + np.maximum(overlap, 0), 0, len(second))]
        - energy_second[np.clip(second_start, 0, len(second))]
    )
    denominator = np.sqrt(
        np.maximum(energy_overlap_first, 0.0) * np.maximum(energy_overlap_second, 0.0)
    ) + 1e-12
    scored = np.abs(correlation) / denominator
    return lags, scored, overlap, min_overlap


def _best_scored_lag(lags, scored, overlap, min_overlap, first_length: int, second_length: int):
    """Best lag from a scored correlation, plus its peak and prominence."""
    # Too few samples to trust a lag.
    if first_length < 8 or second_length < 8:
        return 0, 0.0, 1.0
    valid = overlap >= min_overlap
    scored = np.where(valid, scored, 0.0)
    # No lag overlaps enough samples to score.
    if not np.any(valid):
        return 0, 0.0, 1.0
    best = int(np.argmax(scored))
    peak = float(scored[best])
    guard = max(4, int(0.04 * first_length) if first_length < 2000 else int(0.05 * SR))
    masked = scored.copy()
    masked[max(0, best - guard):best + guard + 1] = 0.0
    second_peak = float(masked.max()) if masked.size else 0.0
    prominence = peak / (second_peak + 1e-6)
    return int(lags[best]), peak, prominence


def _ranked_lags(lags, scored, overlap, min_overlap) -> list[tuple[int, float]]:
    """The strongest lags, highest score first, stopping at the first zero score."""
    scored = np.where(overlap >= min_overlap, scored, 0.0)
    order = np.argsort(scored)[::-1]
    ranked = []
    # Keep the same short list the lag search already used.
    for index in order[:400]:
        # A zero score means the remaining lags did not overlap enough to count.
        if scored[index] <= 0:
            break
        ranked.append((int(lags[index]), float(scored[index])))
    return ranked


def _cross_correlation_lag(first: np.ndarray, second: np.ndarray) -> tuple[int, float, float]:
    """Lag that shifts `second` onto `first`, plus overlap-normalized peak and prominence.

    A positive lag means the matching event is later in `first` than in
    `second`, so `second` is shifted right to line up with `first`.
    """
    # Too few samples to trust a lag.
    if len(first) < 8 or len(second) < 8:
        return 0, 0.0, 1.0
    lags, scored, overlap, min_overlap = _scored_correlation(first, second)
    return _best_scored_lag(lags, scored, overlap, min_overlap, len(first), len(second))


def _top_lags(scored_lags: list[tuple[int, float]], best_peak: float, limit: int = 6) -> list[tuple[int, float]]:
    """Strong waveform lags, including repeats that sit just under the best peak."""
    chosen = []
    seen = []
    guard = int(0.05 * SR)
    # Keep the strongest lags that are far enough apart.
    for lag, peak in scored_lags:
        # Stop once the remaining lags are clearly weaker than the best peak.
        if peak < max(MIN_PEAK, best_peak - 0.08):
            break
        # A lag close to one already kept is the same lock, not a new repeat.
        if any(abs(lag - previous) < guard for previous in seen):
            continue
        chosen.append((lag, peak))
        seen.append(lag)
        # Six candidate lags are enough to cover a repeating song.
        if len(chosen) >= limit:
            break
    return chosen or [(0, 0.0)]


def _overlap(first_length: int, second_length: int, lag: int) -> int:
    # lag > 0: the second signal is shifted right, so its first sample aligns with first[lag]
    """Return how many samples overlap at this lag."""
    first_start = max(0, lag)
    second_start = max(0, -lag)
    return max(0, min(first_length - first_start, second_length - second_start))


def _refine(mix: np.ndarray, reference: np.ndarray, lag: int, radius: int) -> int | None:
    # Convert once. Each candidate lag then scores the same samples the
    # per-lag conversion scored, without converting the whole overlap again.
    """Search the lags near the chosen lag and return the best one."""
    mix_float64 = np.asarray(mix, dtype=np.float64)
    reference_float64 = np.asarray(reference, dtype=np.float64)
    best_lag, best_score = lag, -1.0
    # Search every sample lag within the radius and keep the highest score.
    for candidate_lag in range(lag - radius, lag + radius + 1):
        score = _overlap_correlation_float64(mix_float64, reference_float64, candidate_lag)
        # A later equal score does not replace the earlier lag.
        if score > best_score:
            best_score, best_lag = score, candidate_lag
    return best_lag if best_score > 0 else None


def _overlap_correlation(mix: np.ndarray, reference: np.ndarray, lag: int) -> float:
    """Return the correlation of the overlapping samples at this lag."""
    return _overlap_correlation_float64(
        np.asarray(mix, dtype=np.float64),
        np.asarray(reference, dtype=np.float64),
        lag,
    )


def _overlap_correlation_float64(mix: np.ndarray, reference: np.ndarray, lag: int) -> float:
    """Return the correlation of the overlapping samples, using the arrays already converted."""
    mix_start = max(0, lag)
    reference_start = max(0, -lag)
    overlap_length = _overlap(len(mix), len(reference), lag)
    # Fewer than 32 overlapping samples is too short to score.
    if overlap_length < 32:
        return 0.0
    # Copy the overlap so the mean subtraction does not change the source.
    mix_overlap = np.array(mix[mix_start:mix_start + overlap_length], dtype=np.float64, copy=True)
    reference_overlap = np.array(
        reference[reference_start:reference_start + overlap_length], dtype=np.float64, copy=True
    )
    mix_overlap -= mix_overlap.mean()
    reference_overlap -= reference_overlap.mean()
    denominator = (np.linalg.norm(mix_overlap) * np.linalg.norm(reference_overlap)) + 1e-12
    return float(abs(np.dot(mix_overlap, reference_overlap)) / denominator)


def _full_correlation(mix: np.ndarray, aligned: np.ndarray) -> float:
    """Return the correlation of the mix and the aligned reference."""
    length = min(len(mix), len(aligned))
    mix_part = mix[:length].astype(np.float64)
    aligned_part = aligned[:length].astype(np.float64)
    mix_part -= mix_part.mean()
    aligned_part -= aligned_part.mean()
    denominator = (np.linalg.norm(mix_part) * np.linalg.norm(aligned_part)) + 1e-12
    return float(abs(np.dot(mix_part, aligned_part)) / denominator)


def _align(reference: np.ndarray, mix_length: int, lag: int, mix: np.ndarray, drift: bool = True) -> tuple[np.ndarray, float]:
    """Place the reference on the mix timeline and correct a steady clock drift."""
    drift_ppm = _drift_ppm(mix, reference, lag) if drift else 0.0
    placed = reference
    # A bad lag at one end of the file can invent an impossible drift. Keep
    # only a small clock difference, and leave the rest to the room filter.
    if 20 <= abs(drift_ppm) <= 2000:
        # Positive drift: the reference clock ran fast relative to the mix.
        ratio = 1.0 + drift_ppm * 1e-6
        stretched_length = max(1, int(round(len(placed) / ratio)))
        placed = np.interp(
            np.linspace(0, len(reference) - 1, stretched_length),
            np.arange(len(reference)),
            reference,
        ).astype(np.float32)
    aligned = np.zeros(mix_length, dtype=np.float32)
    # lag > 0 means the reference event is later in the mix, so shift the reference right.
    source_start = max(0, -lag)
    destination_start = max(0, lag)
    copy_length = min(len(placed) - source_start, mix_length - destination_start)
    # Copy only when the shifted reference still overlaps the recording.
    if copy_length > 0:
        aligned[destination_start:destination_start + copy_length] = placed[source_start:source_start + copy_length]
    return aligned, drift_ppm


def _drift_ppm(mix: np.ndarray, reference: np.ndarray, lag: int) -> float:
    """Compare lag in the first and last third. Short files skip this."""
    # Drift needs a long recording and a long reference.
    if len(mix) < SR * 20 or len(reference) < SR * 8:
        return 0.0
    span = SR * 4
    lags = []
    # Measure the lag at the start and at the end of the recording.
    for start in (0, len(mix) - span):
        piece = mix[start:start + span]
        local_lag, peak, _prominence = _cross_correlation_lag(piece, reference)
        # A weak lock at either end means the clock difference cannot be trusted.
        if peak < 0.20:
            return 0.0
        # Window lag is relative to the piece. Convert back to the full mix.
        lags.append((start, local_lag + start))
    elapsed_seconds = (lags[1][0] - lags[0][0]) / SR
    # The two windows must be apart in time.
    if elapsed_seconds <= 0:
        return 0.0
    lag_change = lags[1][1] - lags[0][1]
    drift = float(lag_change / elapsed_seconds / SR * 1e6)
    # A drift past 2000 parts per million is treated as a bad lag, not a clock difference.
    if abs(drift) > 2000:
        return 0.0
    return drift


def _subtract(mix: np.ndarray, aligned_reference: np.ndarray) -> np.ndarray:
    """Estimate the room path from the aligned reference and subtract it."""
    fft_length, hop = 512, 128
    window = np.hanning(fft_length).astype(np.float64)
    mix_spectrum = _short_time_spectrum(mix, fft_length, hop, window)
    reference_spectrum = _short_time_spectrum(aligned_reference, fft_length, hop, window)
    frame_count = min(len(mix_spectrum), len(reference_spectrum))
    mix_spectrum, reference_spectrum = mix_spectrum[:frame_count], reference_spectrum[:frame_count]
    # Smooth the transfer function over time. Speech is poorly correlated with
    # the reference, so the average path follows the music or the background noise.
    cross_power = np.zeros(mix_spectrum.shape[1], dtype=np.complex128)
    reference_power_smooth = np.zeros(mix_spectrum.shape[1], dtype=np.float64)
    cancelled_spectrum = np.zeros_like(mix_spectrum)
    smoothing = 0.85
    reference_power = np.mean(np.abs(reference_spectrum) ** 2, axis=1)
    floor = float(np.median(reference_power) * 0.15 + 1e-12)
    # Update the room path on each frame, then subtract the predicted reference.
    for frame_index in range(frame_count):
        reference_bins = reference_spectrum[frame_index]
        mix_bins = mix_spectrum[frame_index]
        # Update the path only when this frame of the reference is loud enough.
        if reference_power[frame_index] >= floor:
            cross_power = smoothing * cross_power + (1 - smoothing) * (mix_bins * np.conj(reference_bins))
            reference_power_smooth = (
                smoothing * reference_power_smooth + (1 - smoothing) * (np.abs(reference_bins) ** 2)
            )
        room_path = cross_power / (reference_power_smooth + 1e-8)
        # Keep the estimate from exploding on quiet reference bins.
        path_magnitude = np.abs(room_path)
        room_path = np.where(path_magnitude > 8.0, room_path * (8.0 / (path_magnitude + 1e-12)), room_path)
        echo = room_path * reference_bins
        # Do not subtract more than the mixture bin.
        scale = np.minimum(1.0, (np.abs(mix_bins) + 1e-8) / (np.abs(echo) + 1e-8))
        cancelled_spectrum[frame_index] = mix_bins - echo * scale
    cancelled = _inverse_short_time_spectrum(cancelled_spectrum, fft_length, hop, window, len(mix))
    return cancelled


def _short_time_spectrum(samples: np.ndarray, fft_length: int, hop: int, window: np.ndarray) -> np.ndarray:
    """Return the short-time spectrum of the samples."""
    samples = np.asarray(samples, dtype=np.float64)
    # Pad a clip shorter than one analysis window.
    if len(samples) < fft_length:
        samples = np.pad(samples, (0, fft_length - len(samples)))
    frame_count = 1 + (len(samples) - fft_length) // hop
    frames = np.lib.stride_tricks.as_strided(
        samples, shape=(frame_count, fft_length), strides=(samples.strides[0] * hop, samples.strides[0])
    ).copy()
    return np.fft.rfft(frames * window, axis=1)


def _inverse_short_time_spectrum(
    spectrum: np.ndarray, fft_length: int, hop: int, window: np.ndarray, length: int
) -> np.ndarray:
    """Rebuild the samples from the short-time spectrum."""
    frames = np.fft.irfft(spectrum, n=fft_length, axis=1) * window
    samples = np.zeros(hop * (len(frames) - 1) + fft_length, dtype=np.float64)
    window_sum = np.zeros_like(samples)
    window_squared = window ** 2
    # Overlap-add each windowed frame, and keep the window weight at each sample.
    for frame_index, frame in enumerate(frames):
        start = frame_index * hop
        samples[start:start + fft_length] += frame
        window_sum[start:start + fft_length] += window_squared
    samples = samples / np.maximum(window_sum, 1e-8)
    # Pad when the overlap-add result is shorter than the recording.
    if len(samples) < length:
        samples = np.pad(samples, (0, length - len(samples)))
    return samples[:length]


def _root_mean_square(samples: np.ndarray) -> float:
    """Return the root-mean-square level of the samples."""
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)) + 1e-18))
