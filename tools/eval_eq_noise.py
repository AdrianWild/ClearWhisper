#!/usr/bin/env python3
"""Equalizer and noise-cancellation check on real background noise.

Speech is LibriSpeech test-clean. Noise is the DEMAND recordings (street traffic,
a public square, a car, a bus, a metro, a kitchen, a washing machine, an office,
a station, and a busy cafeteria) plus a table fan and an air-conditioner hum.
Each speech clip is mixed with each noise. The default mix is 5 dB; `--snr 0`
writes the harder set.

For every mix the script scores the untouched audio and each treatment:
high-pass, a speech-band lift, a high-frequency cut, those three together,
noisereduce, MetricGAN+, and each denoiser mixed back with 30% of the original.
It reports words wrong, and SI-SDR against the clean speech as the listening
score. Higher SI-SDR is closer to the clean clip.

    .venv/bin/python tools/eval_eq_noise.py
    .venv/bin/python tools/eval_eq_noise.py --snr 0 --report docs/checks/eq_noise_check_0db.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cwlib.asr import SR, load_audio, load_model, transcribe  # noqa: E402
from cwlib.enhance import enhance  # noqa: E402
from tools.eval_confidence import align_correct  # noqa: E402

SPEECH_DIR = ROOT / "data" / "raw" / "librispeech" / "LibriSpeech" / "test-clean"
NOISE_DIR = ROOT / "data" / "raw" / "eq_noise"
REPORT = ROOT / "docs" / "checks" / "eq_noise_check.txt"

NOISES = {
    "STRAFFIC": "street traffic",
    "SPSQUARE": "public square",
    "TCAR": "car",
    "TBUS": "bus",
    "TMETRO": "metro",
    "DKITCHEN": "kitchen",
    "DWASHING": "washing machine",
    "OOFFICE": "office",
    "PSTATION": "station",
    "PCAFETER": "cafeteria",
    "FAN": "table fan",
    "HUM": "air-conditioner hum",
}
METHODS = (
    "none",
    "highpass",
    "speech_lift",
    "highcut",
    "eq_all",
    "noisereduce",
    "noisereduce_mix",
    "metricgan",
    "metricgan_mix",
)
SNR_DB = 5.0
N_CLIPS = 6


def speech_clips() -> list[tuple[Path, str]]:
    """Return one LibriSpeech clip from each of the first speakers, long enough to score."""
    found = []
    # Each transcript file lists the clips in its folder.
    for transcript_file in sorted(SPEECH_DIR.rglob("*.trans.txt")):
        # Read each clip named in this transcript file.
        for line in transcript_file.read_text().splitlines():
            clip_id, _, text = line.partition(" ")
            wav = transcript_file.parent / f"{clip_id}.flac"
            # A missing recording or an empty transcript cannot be scored.
            if wav.is_file() and text.strip():
                found.append((wav, text.strip()))
    # One clip from each of the first speakers, long enough to score.
    picked = []
    seen = set()
    # Keep the first clip of each speaker.
    for wav, text in found:
        speaker = wav.parent.parent.name
        # A speaker already chosen is skipped.
        if speaker in seen:
            continue
        audio = load_audio(wav)
        seconds = len(audio) / SR
        # Keep a clip that is long enough to score and short enough to mix.
        if 4.0 <= seconds <= 12.0 and len(text.split()) >= 8:
            picked.append((wav, text))
            seen.add(speaker)
        if len(picked) >= N_CLIPS:
            break
    # Too few clips means the LibriSpeech set is incomplete.
    if len(picked) < N_CLIPS:
        raise SystemExit(f"error: found only {len(picked)} usable LibriSpeech clips")
    return picked


def noise_clip(name: str, sample_count: int) -> np.ndarray:
    """Return sample_count samples of the named noise, repeated if the recording is short."""
    wavs = sorted((NOISE_DIR / name).rglob("ch01.wav"))
    # Some noise folders have no channel-1 file, so any wav is used.
    if not wavs:
        wavs = sorted((NOISE_DIR / name).rglob("*.wav"))
    if not wavs:
        raise SystemExit(f"error: no wav in {NOISE_DIR / name}")
    audio = load_audio(wavs[0])
    # A short recording is repeated until it covers the speech.
    if len(audio) < sample_count:
        repeats = int(np.ceil(sample_count / len(audio)))
        audio = np.tile(audio, repeats)
    # The fan recording opens with the fan off. The hum is taken from the middle.
    if name == "FAN":
        # The recording opens with the fan off. Four seconds in, it is on high.
        start = 4 * SR
        if start + sample_count > len(audio):
            audio = np.tile(audio[start:], int(np.ceil((start + sample_count) / max(1, len(audio) - start))) + 1)
            start = 0
    elif name == "HUM":
        start = max(0, (len(audio) - sample_count) // 2)
    else:
        # Start a little way in, so the clip is not the recorder's first moment.
        start = min(SR, max(0, len(audio) - sample_count))
    return audio[start:start + sample_count].astype(np.float32)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Return the speech mixed with the noise at the requested signal-to-noise ratio."""
    speech_rms = np.sqrt(np.mean(speech ** 2) + 1e-12)
    noise_rms = np.sqrt(np.mean(noise ** 2) + 1e-12)
    target = speech_rms / (10 ** (snr_db / 20))
    mixed = speech + noise * (target / noise_rms)
    peak = np.max(np.abs(mixed)) + 1e-12
    # A mix that would clip is scaled back under full scale.
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def highpass(audio: np.ndarray) -> np.ndarray:
    """Return the audio with frequencies below 100 Hz removed."""
    sections = butter(4, 100, btype="highpass", fs=SR, output="sos")
    return sosfiltfilt(sections, audio).astype(np.float32)


def highcut(audio: np.ndarray) -> np.ndarray:
    """Return the audio with frequencies above 6 kHz removed."""
    sections = butter(4, 6000, btype="lowpass", fs=SR, output="sos")
    return sosfiltfilt(sections, audio).astype(np.float32)


def speech_lift(audio: np.ndarray) -> np.ndarray:
    """Lift 1–4 kHz by about 4 dB and leave the rest."""
    sections = butter(2, [1000, 4000], btype="bandpass", fs=SR, output="sos")
    band = sosfiltfilt(sections, audio)
    return (audio + band * (10 ** (4 / 20) - 1)).astype(np.float32)


def apply_method(method: str, audio: np.ndarray) -> np.ndarray:
    """Return the audio after the named treatment."""
    # Each method name selects one treatment. An unknown name stops the run.
    if method == "none":
        return audio
    if method == "highpass":
        return highpass(audio)
    if method == "speech_lift":
        return speech_lift(audio)
    if method == "highcut":
        return highcut(audio)
    if method == "eq_all":
        return highcut(speech_lift(highpass(audio)))
    if method in ("noisereduce", "noisereduce_mix", "metricgan", "metricgan_mix"):
        return enhance(audio, method)
    raise SystemExit(f"error: unknown method {method}")


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Return the scale-invariant signal-to-distortion ratio of the estimate against the clean speech."""
    length = min(len(reference), len(estimate))
    clean = reference[:length].astype(np.float64)
    treated = estimate[:length].astype(np.float64)
    clean = clean - clean.mean()
    treated = treated - treated.mean()
    scale = np.dot(treated, clean) / (np.dot(clean, clean) + 1e-12)
    target = scale * clean
    leftover = treated - target
    return float(10 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(leftover, leftover) + 1e-12)))


def words_wrong(model, audio: np.ndarray, reference: str) -> tuple[int, int]:
    """Return the word errors and the reference word count for this audio."""
    segments, _ = transcribe(model, audio, "en")
    hypothesis = [word["word"] for segment in segments for word in segment["words"]]
    _, errors, reference_words = align_correct(hypothesis, reference)
    return errors, reference_words


def main() -> int:
    """Mix each speech clip with each noise, score every treatment, and write the report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--snr", type=float, default=SNR_DB, help="speech-to-noise ratio in dB")
    args = parser.parse_args()

    clips = speech_clips()
    model = load_model("small")
    # errors, words, SI-SDR sum, count
    totals = {name: {method: [0, 0, 0.0, 0] for method in METHODS} for name in ["clean", *NOISES]}

    # Score the clean clip and each noise mix.
    for clip_number, (wav, text) in enumerate(clips, 1):
        speech = load_audio(wav)
        groups = [("clean", speech)]
        # Each noise is mixed with this speech at the requested level.
        for noise_name in NOISES:
            groups.append((noise_name, mix_at_snr(speech, noise_clip(noise_name, len(speech)), args.snr)))
        # Each group is scored with every treatment.
        for group, audio in groups:
            # Score this group with each treatment.
            for method in METHODS:
                treated = apply_method(method, audio)
                errors, reference_words = words_wrong(model, treated, text)
                score = si_sdr(speech, treated)
                row = totals[group][method]
                row[0] += errors
                row[1] += reference_words
                row[2] += score
                row[3] += 1
            print(
                f"[{clip_number}/{len(clips)} {group}] "
                + "  ".join(
                    f"{method} {totals[group][method][0] / max(1, totals[group][method][1]):.1%}"
                    for method in METHODS
                ),
                file=sys.stderr,
            )

    lines = [
        "Equalizer and noise cancellation on real background noise.",
        f"Speech: LibriSpeech test-clean, 6 clips. Noise: DEMAND plus a fan and a hum, mixed at {args.snr:g} dB.",
        "Words wrong: lower is better. SI-SDR against the clean speech: higher is better.",
        "",
        f"{'condition':<22} {'method':<16} {'words wrong':>12} {'SI-SDR dB':>10}",
    ]
    # One block of rows for the clean speech and for each noise.
    for group in ["clean", *NOISES]:
        label = "clean speech" if group == "clean" else NOISES[group]
        # Write the score of each treatment.
        for method in METHODS:
            errors, reference_words, distortion, count = totals[group][method]
            lines.append(
                f"{label:<22} {method:<16} {errors / max(1, reference_words):>11.1%} {distortion / max(1, count):>10.2f}"
            )
        lines.append("")

    lines.append("Overall, noisy mixes only (clean speech left out):")
    # The overall line adds every noise and leaves the clean speech out.
    for method in METHODS:
        errors = sum(totals[group][method][0] for group in NOISES)
        reference_words = sum(totals[group][method][1] for group in NOISES)
        distortion = sum(totals[group][method][2] for group in NOISES)
        count = sum(totals[group][method][3] for group in NOISES)
        lines.append(f"  {method:<16} words wrong {errors / max(1, reference_words):.1%}   SI-SDR {distortion / max(1, count):.2f} dB")

    args.report.write_text("\n".join(lines) + "\n")
    print(args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
