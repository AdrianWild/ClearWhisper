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


def matched_pairs(hyp: list[dict], ref: list[dict]):
    """Yield (hyp_word, ref_word, position) for words that map one-to-one and are equal."""
    h_tok = [norm_tokens(w["word"]) for w in hyp]
    r_tok = [norm_tokens(w["word"]) for w in ref]
    hs = [" ".join(t) for t in h_tok]
    rs = [" ".join(t) for t in r_tok]
    sm = difflib.SequenceMatcher(a=rs, b=hs, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                ri, hi = i1 + k, j1 + k
                pos = "first" if ri == 0 else "last" if ri == len(ref) - 1 else "middle"
                yield hyp[hi], ref[ri], pos


def summary(label: str, d: np.ndarray) -> str:
    if len(d) == 0:
        return f"  {label:<22} (none)"
    a = np.abs(d)
    return (f"  {label:<22} n={len(d):4d}  median {np.median(d):+.3f}s  |median| {np.median(a):.3f}s  "
            f"90th pct |err| {np.percentile(a, 90):.3f}s  within 0.1s {np.mean(a <= 0.1):5.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--model", default="small")
    ap.add_argument("--language", default="en")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--align", action="store_true", help="also score forced-aligned times")
    args = ap.parse_args()

    clips = sorted(f for f in args.data.rglob("*") if f.suffix.lower() in MEDIA
                   and f.with_suffix(".ref_words.json").exists())
    clips = [c for c in clips if has_audio_stream(c)]  # silent clips are for the lip-reading phase
    if not clips:
        sys.exit(f"no media files with .ref_words.json under {args.data}")
    model = load_model(args.model)
    aligner = None
    if args.align:
        from cwlib.align import Aligner
        aligner = Aligner()
    methods = ["whisper"] + (["aligned"] if aligner else [])
    keys = ("start_all", "end_all", "start_first", "end_last", "start_middle", "end_middle")
    errs = {m: {k: [] for k in keys} for m in methods}
    for k, clip in enumerate(clips, 1):
        audio = load_audio(clip)
        segs, _ = transcribe(model, audio, args.language)
        versions = {"whisper": segs}
        if aligner:
            versions["aligned"] = aligner.align(audio, segs)
        ref = json.loads(clip.with_suffix(".ref_words.json").read_text())
        for m, sg in versions.items():
            hyp = [w for s in sg for w in s["words"]]
            e = errs[m]
            for h, r, pos in matched_pairs(hyp, ref):
                ds, de = h["start"] - r["start"], h["end"] - r["end"]
                e["start_all"].append(ds)
                e["end_all"].append(de)
                if pos == "first":
                    e["start_first"].append(ds)
                elif pos == "last":
                    e["end_last"].append(de)
                else:
                    e["start_middle"].append(ds)
                    e["end_middle"].append(de)
        print(f"[{k}/{len(clips)}] {clip.name}", file=sys.stderr)

    lines = [f"model: {args.model}   data: {args.data}   clips: {len(clips)}",
             "error = ClearWhisper time minus reference time (negative = too early)"]
    labels = {"start_all": "start, all words", "end_all": "end, all words",
              "start_first": "start, first word", "end_last": "end, last word",
              "start_middle": "start, middle words", "end_middle": "end, middle words"}
    for m in methods:
        lines += ["", f"[{m}]"] + [summary(labels[k], np.array(v)) for k, v in errs[m].items()]
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
