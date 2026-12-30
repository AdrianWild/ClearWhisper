#!/usr/bin/env python3
"""Measure word timing error against reference word times.

Input: folder of media files, each with <clip>.ref_words.json:
  [{"word": "bin", "start": 0.95, "end": 1.18}, ...]   (seconds)
(e.g. from tools/import_grid.py).

For every recognised word that matches its reference word one-to-one, reports
how far its start and end times are from the reference: median and 90th
percentile absolute error, share within 0.1 s, and the same for the first and
last word of each clip (where Whisper is known to be worst).
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cwlib.asr import has_audio_stream, load_audio, load_model, transcribe  # noqa: E402
from tools.eval_confidence import MEDIA, norm_tokens  # noqa: E402


def matched_pairs(hypothesis: list[dict], reference: list[dict]):
    """Yield (hyp_word, ref_word, position) for words that map one-to-one and are equal."""
    hypothesis_tokens = [norm_tokens(word["word"]) for word in hypothesis]
    reference_tokens = [norm_tokens(word["word"]) for word in reference]
    hypothesis_text = [" ".join(tokens) for tokens in hypothesis_tokens]
    reference_text = [" ".join(tokens) for tokens in reference_tokens]
    matcher = difflib.SequenceMatcher(a=reference_text, b=hypothesis_text, autojunk=False)
    # Only an equal stretch pairs words one to one.
    for tag, reference_start, reference_end, hypothesis_start, hypothesis_end in matcher.get_opcodes():
        if tag == "equal":
            # Pair each matched word in this stretch.
            for offset in range(reference_end - reference_start):
                reference_index, hypothesis_index = reference_start + offset, hypothesis_start + offset
                position = "first" if reference_index == 0 else "last" if reference_index == len(reference) - 1 else "middle"
                yield hypothesis[hypothesis_index], reference[reference_index], position


def summary(label: str, errors: np.ndarray) -> str:
    """Return one timing-error line, or a note that this group has no words."""
    # An empty group cannot be summarised.
    if len(errors) == 0:
        return f"  {label:<22} (none)"
    absolute = np.abs(errors)
    return (f"  {label:<22} n={len(errors):4d}  median {np.median(errors):+.3f}s  |median| {np.median(absolute):.3f}s  "
            f"90th pct |err| {np.percentile(absolute, 90):.3f}s  within 0.1s {np.mean(absolute <= 0.1):5.1%}")


def main() -> None:
    """Score word start and end times against the reference word times."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="en")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--align", action="store_true", help="also score forced-aligned times")
    args = parser.parse_args()

    clips = sorted(path for path in args.data.rglob("*") if path.suffix.lower() in MEDIA
                   and path.with_suffix(".ref_words.json").exists())
    clips = [clip for clip in clips if has_audio_stream(clip)]  # silent clips are for the lip-reading phase
    # A folder with no timed references cannot be scored.
    if not clips:
        sys.exit(f"no media files with .ref_words.json under {args.data}")
    model = load_model(args.model)
    aligner = None
    # Forced alignment is loaded only when --align is given.
    if args.align:
        from cwlib.align import Aligner
        aligner = Aligner()
    methods = ["whisper"] + (["aligned"] if aligner else [])
    keys = ("start_all", "end_all", "start_first", "end_last", "start_middle", "end_middle")
    errors = {method: {key: [] for key in keys} for method in methods}
    # Score each clip, and the aligned times too when the aligner is on.
    for clip_number, clip in enumerate(clips, 1):
        audio = load_audio(clip)
        segments, _ = transcribe(model, audio, args.language)
        versions = {"whisper": segments}
        if aligner:
            versions["aligned"] = aligner.align(audio, segments)
        reference = json.loads(clip.with_suffix(".ref_words.json").read_text())
        # Collect the start and end errors of each matched word.
        for method, timed_segments in versions.items():
            hypothesis = [word for segment in timed_segments for word in segment["words"]]
            method_errors = errors[method]
            # Measure the start and end error of each matched word.
            for hypothesis_word, reference_word, position in matched_pairs(hypothesis, reference):
                start_error = hypothesis_word["start"] - reference_word["start"]
                end_error = hypothesis_word["end"] - reference_word["end"]
                method_errors["start_all"].append(start_error)
                method_errors["end_all"].append(end_error)
                # The first word, the last word, and the middle words are also reported on their own.
                if position == "first":
                    method_errors["start_first"].append(start_error)
                elif position == "last":
                    method_errors["end_last"].append(end_error)
                else:
                    method_errors["start_middle"].append(start_error)
                    method_errors["end_middle"].append(end_error)
        print(f"[{clip_number}/{len(clips)}] {clip.name}", file=sys.stderr)

    lines = [f"model: {args.model}   data: {args.data}   clips: {len(clips)}",
             "error = ClearWhisper time minus reference time (negative = too early)"]
    labels = {"start_all": "start, all words", "end_all": "end, all words",
              "start_first": "start, first word", "end_last": "end, last word",
              "start_middle": "start, middle words", "end_middle": "end, middle words"}
    # One block of timing lines for each timing method.
    for method in methods:
        lines += ["", f"[{method}]"] + [summary(labels[key], np.array(values)) for key, values in errors[method].items()]
    report = "\n".join(lines)
    print(report)
    # Write the same report when a path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
