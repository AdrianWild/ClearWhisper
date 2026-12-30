#!/usr/bin/env python3
"""Does noise removal before recognition help? (Phase 3 experiment)

Usage: tools/eval_enhancement.py data/real/poor_audio data/synthetic/babble_+0dB ... --model small

For every labelled clip in each folder, recognises the audio once per method in
cwlib/enhance.py and reports words wrong (WER) per folder and method.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.asr import has_audio_stream, load_audio, load_model, transcribe  # noqa: E402
from cwlib.enhance import METHODS, enhance  # noqa: E402
from tools.eval_confidence import MEDIA, align_correct  # noqa: E402


def main() -> None:
    """Score each noise-removal method on the labelled clips and print the words-wrong table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="en")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    methods = args.methods.split(",")

    model = load_model(args.model)
    table = {}
    # Each folder is scored on its own labelled clips.
    for folder in args.folders:
        clips = sorted(path for path in folder.glob("*") if path.suffix.lower() in MEDIA
                       and path.with_suffix(".txt").exists() and has_audio_stream(path))
        totals = {method: [0, 0] for method in methods}
        # Recognise each clip once per method and add the word errors.
        for clip_number, clip in enumerate(clips, 1):
            audio = load_audio(clip)
            reference = clip.with_suffix(".txt").read_text()
            # Recognise this clip after each enhancement.
            for method in methods:
                segments, _ = transcribe(model, enhance(audio, method), args.language)
                _, errors, reference_words = align_correct(
                    [word["word"] for segment in segments for word in segment["words"]], reference)
                totals[method][0] += errors
                totals[method][1] += reference_words
            print(f"[{folder.name} {clip_number}/{len(clips)}] " +
                  "  ".join(f"{method} {totals[method][0] / max(1, totals[method][1]):.1%}" for method in methods),
                  file=sys.stderr)
        table[str(folder)] = {method: totals[method][0] / max(1, totals[method][1]) for method in methods}

    lines = [f"Words wrong (WER) by noise-removal method, Whisper {args.model}. Lower is better.", "",
             f"  {'folder':<32}" + "".join(f"{method:>17}" for method in methods)]
    # One report row per folder.
    for folder_name, row in table.items():
        lines.append(f"  {folder_name:<32}" + "".join(f"{row[method]:17.1%}" for method in methods))
    report = "\n".join(lines)
    print(report)
    # Write the same table when a report path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
