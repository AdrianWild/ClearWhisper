#!/usr/bin/env python3
"""Fit the noise-aware word confidence model (Phase 2) and report how honest it is.

Usage:
  tools/fit_confidence.py data/real data/synthetic data/grid --model small \
      --out models/confidence_small.json --report docs/checks/confidence_model_small.txt

For each labelled clip (media + .txt), recognises it, computes per-word features
(cwlib/confidence.py) and marks each word right/wrong against the reference.
Clips are split into fit/test halves by name. Compares on the held-out half:
  raw        the model's own word probability
  platt      one global correction curve on the raw probability
  features   the noise-aware model (what clearwhisper.py uses)
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.asr import has_audio_stream, load_audio, load_model, transcribe  # noqa: E402
from cwlib.confidence import FEATURES, ConfidenceModel, word_features  # noqa: E402
from tools.eval_confidence import MEDIA, align_correct, ece, fit_platt  # noqa: E402


def collect(data: Path, model_name: str, language: str, get_model) -> list[dict]:
    """Recognise each labelled clip and store its word features, reusing the cache when the clip is unchanged."""
    cache = data / f".features_cache_{model_name}.jsonl"
    cached = {}
    # Reload earlier feature rows so an unchanged clip is not recognised again.
    if cache.exists():
        # Reload each cached feature row.
        for line in cache.read_text().splitlines():
            record = json.loads(line)
            cached[(record["path"], record["ref"], tuple(record["features"]))] = record
    clips = sorted(path for path in data.rglob("*") if path.suffix.lower() in MEDIA and path.with_suffix(".txt").exists())
    clips = [clip for clip in clips if has_audio_stream(clip)]
    records = []
    # Recognise each clip with sound, or reuse the cached features.
    for clip_number, clip in enumerate(clips, 1):
        reference = clip.with_suffix(".txt").read_text()
        relative = str(clip.relative_to(data))
        key = (relative, reference, tuple(FEATURES))
        # A cached clip with the same reference and feature list is reused.
        if key in cached:
            records.append(cached[key])
            continue
        audio = load_audio(clip)
        segments, _ = transcribe(get_model(), audio, language)
        words = [word for segment in segments for word in segment["words"]]
        features = word_features(segments, audio)
        flags, errors, reference_words = align_correct([word["word"] for word in words], reference)
        condition = f"{data.name}/{clip.parent.relative_to(data)}" if clip.parent != data else data.name
        records.append({"path": relative, "ref": reference, "features": FEATURES, "clip": clip.stem, "condition": condition,
                        "errors": errors, "ref_words": reference_words,
                        "words": [{"word": word["word"], "p": word["probability"], "x": feature, "correct": flag}
                                  for word, feature, flag in zip(words, features, flags) if flag is not None]})
        print(f"[{clip_number}/{len(clips)}] {condition}/{clip.stem}: {errors}/{reference_words} errors", file=sys.stderr)
        # Save progress every ten clips so a long run can be resumed from the cache.
        if clip_number % 10 == 0:  # save progress
            cache.write_text("".join(json.dumps(record) + "\n" for record in records))
    cache.write_text("".join(json.dumps(record) + "\n" for record in records))
    return records


def is_fit(record: dict) -> bool:
    """True when this clip name belongs to the half used for fitting."""
    return zlib.crc32(record["clip"].encode()) % 2 == 0


def arrays(records):
    """Return the feature rows, the raw probabilities, and the correct flags."""
    features = np.array([word["x"] for record in records for word in record["words"]], dtype=float).reshape(-1, len(FEATURES))
    probabilities = np.array([word["p"] for record in records for word in record["words"]], dtype=float)
    correct = np.array([word["correct"] for record in records for word in record["words"]], dtype=float)
    return features, probabilities, correct


def logloss(predicted, correct):
    """Return the mean log loss of the predicted probabilities."""
    predicted = np.clip(predicted, 1e-6, 1 - 1e-6)
    return float(-np.mean(correct * np.log(predicted) + (1 - correct) * np.log(1 - predicted)))


def main() -> None:
    """Fit the confidence model and report the held-out clips."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, nargs="+")
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="en")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    holder = {}

    def get_model():
        """Load the speech model once and return it."""
        # The model is loaded on the first clip that is not already cached.
        if "model" not in holder:
            holder["model"] = load_model(args.model)
        return holder["model"]

    records = [record for folder in args.data for record in collect(folder, args.model, args.language, get_model)]
    fit = [record for record in records if is_fit(record)]
    test = [record for record in records if not is_fit(record)]
    fit_features, fit_probabilities, fit_correct = arrays(fit)

    slope, intercept = fit_platt(fit_probabilities, fit_correct)
    model = ConfidenceModel.fit(fit_features, fit_correct, meta={"whisper_model": args.model, "fit_words": int(len(fit_correct)),
                                                                "data": [str(folder) for folder in args.data]})
    # Save the fitted model when an output path was given.
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.out)

    def platt(probabilities):
        """Return the probabilities after the fitted Platt curve."""
        clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
        return 1 / (1 + np.exp(-(slope * np.log(clipped / (1 - clipped)) + intercept)))

    lines = [f"whisper model: {args.model}   fit words: {len(fit_correct)}   test words: {len(arrays(test)[2])}",
             f"saved: {args.out}" if args.out else "", "",
             "Held-out clips. ECE = average gap between stated and actual % right (0 = honest).",
             f"  {'condition':<26}{'words':>6}{'right':>7}{'raw':>7}{'platt':>7}{'model':>7}"
             f"{'ECE raw':>9}{'ECE platt':>10}{'ECE model':>10}"]
    by_condition = defaultdict(list)
    # Group the held-out clips by condition.
    for record in test:
        by_condition[record["condition"]].append(record)
    by_condition["ALL"] = test
    # Report each condition, with ALL last.
    for condition in sorted(by_condition, key=lambda name: (name == "ALL", name)):
        features, probabilities, correct = arrays(by_condition[condition])
        # A condition with no held-out words is left out.
        if len(correct) == 0:
            continue
        platt_probabilities, model_probabilities = platt(probabilities), model.predict(features)
        lines.append(f"  {condition:<26}{len(correct):6d}{correct.mean():7.1%}{probabilities.mean():7.1%}"
                     f"{platt_probabilities.mean():7.1%}{model_probabilities.mean():7.1%}"
                     f"{ece(probabilities, correct):9.3f}{ece(platt_probabilities, correct):10.3f}"
                     f"{ece(model_probabilities, correct):10.3f}")
    features, probabilities, correct = arrays(test)
    lines += ["", f"log-loss (lower is better): raw {logloss(probabilities, correct):.3f}  "
                  f"platt {logloss(platt(probabilities), correct):.3f}  "
                  f"model {logloss(model.predict(features), correct):.3f}", "",
              "Model weights (standardised features; positive = more likely right):"]
    lines += [f"  {name:<18}{weight:+.3f}" for name, weight in sorted(zip(FEATURES, model.coef), key=lambda item: -abs(item[1]))]
    report = "\n".join(lines)
    print(report)
    # Write the same report when a path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
