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
    found = []
    for trans in sorted(SPEECH_DIR.rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, _, text = line.partition(" ")
            wav = trans.parent / f"{uid}.flac"
            if wav.is_file() and text.strip():
                found.append((wav, text.strip()))
    # One clip from each of the first speakers, long enough to score.
    picked = []
    seen = set()
    for wav, text in found:
        speaker = wav.parent.parent.name
        if speaker in seen:
            continue
        audio = load_audio(wav)
        seconds = len(audio) / SR
        if 4.0 <= seconds <= 12.0 and len(text.split()) >= 8:
            picked.append((wav, text))
            seen.add(speaker)
        if len(picked) >= N_CLIPS:
            break
    if len(picked) < N_CLIPS:
        raise SystemExit(f"error: found only {len(picked)} usable LibriSpeech clips")
    return picked


def noise_clip(name: str, n: int) -> np.ndarray:
    wavs = sorted((NOISE_DIR / name).rglob("ch01.wav"))
    if not wavs:
        wavs = sorted((NOISE_DIR / name).rglob("*.wav"))
    if not wavs:
        raise SystemExit(f"error: no wav in {NOISE_DIR / name}")
    audio = load_audio(wavs[0])
    if len(audio) < n:
        reps = int(np.ceil(n / len(audio)))
        audio = np.tile(audio, reps)
    if name == "FAN":
        # The recording opens with the fan off. Four seconds in, it is on high.
        start = 4 * SR
        if start + n > len(audio):
            audio = np.tile(audio[start:], int(np.ceil((start + n) / max(1, len(audio) - start))) + 1)
            start = 0
    elif name == "HUM":
        start = max(0, (len(audio) - n) // 2)
    else:
        # Start a little way in, so the clip is not the recorder's first moment.
        start = min(SR, max(0, len(audio) - n))
    return audio[start:start + n].astype(np.float32)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    speech_rms = np.sqrt(np.mean(speech ** 2) + 1e-12)
    noise_rms = np.sqrt(np.mean(noise ** 2) + 1e-12)
    target = speech_rms / (10 ** (snr_db / 20))
    mixed = speech + noise * (target / noise_rms)
    peak = np.max(np.abs(mixed)) + 1e-12
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def highpass(audio: np.ndarray) -> np.ndarray:
    sos = butter(4, 100, btype="highpass", fs=SR, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def highcut(audio: np.ndarray) -> np.ndarray:
    sos = butter(4, 6000, btype="lowpass", fs=SR, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def speech_lift(audio: np.ndarray) -> np.ndarray:
    """Lift 1–4 kHz by about 4 dB and leave the rest."""
    sos = butter(2, [1000, 4000], btype="bandpass", fs=SR, output="sos")
    band = sosfiltfilt(sos, audio)
    return (audio + band * (10 ** (4 / 20) - 1)).astype(np.float32)


def apply(method: str, audio: np.ndarray) -> np.ndarray:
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
    n = min(len(reference), len(estimate))
    ref = reference[:n].astype(np.float64)
    est = estimate[:n].astype(np.float64)
    ref = ref - ref.mean()
    est = est - est.mean()
    scale = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    target = scale * ref
    noise = est - target
    return float(10 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(noise, noise) + 1e-12)))


def words_wrong(model, audio: np.ndarray, ref: str) -> tuple[int, int]:
    segs, _ = transcribe(model, audio, "en")
    hyp = [w["word"] for s in segs for w in s["words"]]
    _, errs, n = align_correct(hyp, ref)
    return errs, n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--snr", type=float, default=SNR_DB, help="speech-to-noise ratio in dB")
    args = parser.parse_args()

    clips = speech_clips()
    model = load_model("small")
    # errors, words, SI-SDR sum, count
    totals = {name: {m: [0, 0, 0.0, 0] for m in METHODS} for name in ["clean", *NOISES]}

    for i, (wav, text) in enumerate(clips, 1):
        speech = load_audio(wav)
        groups = [("clean", speech)]
        for noise_name in NOISES:
            groups.append((noise_name, mix_at_snr(speech, noise_clip(noise_name, len(speech)), args.snr)))
        for group, audio in groups:
            for method in METHODS:
                treated = apply(method, audio)
                errs, n = words_wrong(model, treated, text)
                score = si_sdr(speech, treated)
                row = totals[group][method]
                row[0] += errs
                row[1] += n
                row[2] += score
                row[3] += 1
            print(
                f"[{i}/{len(clips)} {group}] "
                + "  ".join(
                    f"{m} {totals[group][m][0] / max(1, totals[group][m][1]):.1%}"
                    for m in METHODS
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
    for group in ["clean", *NOISES]:
        label = "clean speech" if group == "clean" else NOISES[group]
        for method in METHODS:
            errs, n, sdr, count = totals[group][method]
            lines.append(
                f"{label:<22} {method:<16} {errs / max(1, n):>11.1%} {sdr / max(1, count):>10.2f}"
            )
        lines.append("")

    lines.append("Overall, noisy mixes only (clean speech left out):")
    for method in METHODS:
        errs = sum(totals[g][method][0] for g in NOISES)
        n = sum(totals[g][method][1] for g in NOISES)
        sdr = sum(totals[g][method][2] for g in NOISES)
        count = sum(totals[g][method][3] for g in NOISES)
        lines.append(f"  {method:<16} words wrong {errs / max(1, n):.1%}   SI-SDR {sdr / max(1, count):.2f} dB")

    args.report.write_text("\n".join(lines) + "\n")
    print(args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
