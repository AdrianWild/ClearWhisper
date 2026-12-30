#!/usr/bin/env python3
"""Check the audio quality gate against clips whose sound quality is known.

Usage: tools/eval_quality.py data/synthetic/clean data/synthetic/babble_-5dB data/real/clean ... --per-folder 12

For each folder, reports the share of time labelled audio_good / audio_poor /
no_speech, and the words-wrong rate inside good vs poor regions (the point of the
gate: words in 'good' regions should be much more reliable).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.asr import has_audio_stream, load_audio, load_model, transcribe  # noqa: E402
from cwlib.confidence import ConfidenceModel, word_features  # noqa: E402
from cwlib.quality import assess  # noqa: E402
from tools.eval_confidence import MEDIA, align_correct  # noqa: E402


def main() -> None:
    """Print how the quality gate labels each folder, and how often words in each label are right."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--model", default="small")
    parser.add_argument("--per-folder", type=int, default=12)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    model = load_model(args.model)
    confidence = ConfidenceModel.load(ROOT / "models" / f"confidence_{args.model}.json")
    lines = [f"Quality gate check, Whisper {args.model}", "",
             f"  {'folder':<30}{'good':>7}{'poor':>7}{'no_sp':>7}   {'right in good':>14}{'right in poor':>14}"]
    # Each folder is checked on up to --per-folder labelled clips.
    for folder in args.folders:
        clips = sorted(path for path in folder.glob("*") if path.suffix.lower() in MEDIA
                       and path.with_suffix(".txt").exists() and has_audio_stream(path))[: args.per_folder]
        time_by_label = Counter()
        right_by_label = {"audio_good": [], "audio_poor": []}
        # Score each clip, then place each aligned word in the region that holds its midpoint.
        for clip in clips:
            audio = load_audio(clip)
            segments, _ = transcribe(model, audio, "en")
            words = [word for segment in segments for word in segment["words"]]
            probabilities = confidence.predict(word_features(segments, audio)) if words else []
            # Store the calibrated confidence on each word.
            for word, probability in zip(words, probabilities):
                word["conf"] = float(probability)
            regions = assess(audio, len(audio) / 16000, words)
            # Add each region's length to its label.
            for region in regions:
                time_by_label[region["label"]] += region["end"] - region["start"]
            flags, _, _ = align_correct([word["word"] for word in words], clip.with_suffix(".txt").read_text())
            # A word that aligned is counted under the quality label of its midpoint.
            for word, is_right in zip(words, flags):
                # An unaligned word is left out of the right-rate.
                if is_right is None:
                    continue
                midpoint = (word["start"] + word["end"]) / 2
                label = next((region["label"] for region in regions if region["start"] <= midpoint < region["end"]), None)
                if label in right_by_label:
                    right_by_label[label].append(is_right)
            print(f"[{folder.name}] {clip.name}", file=sys.stderr)
        total_time = sum(time_by_label.values()) or 1
        good_rate = (f"{np.mean(right_by_label['audio_good']):.1%} ({len(right_by_label['audio_good'])})"
                     if right_by_label["audio_good"] else "-")
        poor_rate = (f"{np.mean(right_by_label['audio_poor']):.1%} ({len(right_by_label['audio_poor'])})"
                     if right_by_label["audio_poor"] else "-")
        lines.append(f"  {str(folder):<30}{time_by_label['audio_good'] / total_time:7.0%}"
                     f"{time_by_label['audio_poor'] / total_time:7.0%}"
                     f"{time_by_label['no_speech'] / total_time:7.0%}   {good_rate:>14}{poor_rate:>14}")
    report = "\n".join(lines)
    print(report)
    # Write the same table when a report path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
