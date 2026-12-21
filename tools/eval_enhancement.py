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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--model", default="small")
    ap.add_argument("--language", default="en")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    methods = args.methods.split(",")

    model = load_model(args.model)
    table = {}
    for folder in args.folders:
        clips = sorted(f for f in folder.glob("*") if f.suffix.lower() in MEDIA
                       and f.with_suffix(".txt").exists() and has_audio_stream(f))
        tot = {m: [0, 0] for m in methods}
        for k, clip in enumerate(clips, 1):
            audio = load_audio(clip)
            ref = clip.with_suffix(".txt").read_text()
            for m in methods:
                segs, _ = transcribe(model, enhance(audio, m), args.language)
                _, errs, n = align_correct([w["word"] for s in segs for w in s["words"]], ref)
                tot[m][0] += errs
                tot[m][1] += n
            print(f"[{folder.name} {k}/{len(clips)}] " +
                  "  ".join(f"{m} {tot[m][0] / max(1, tot[m][1]):.1%}" for m in methods), file=sys.stderr)
        table[str(folder)] = {m: tot[m][0] / max(1, tot[m][1]) for m in methods}

    lines = [f"Words wrong (WER) by noise-removal method, Whisper {args.model}. Lower is better.", "",
             f"  {'folder':<32}" + "".join(f"{m:>17}" for m in methods)]
    for f, row in table.items():
        lines.append(f"  {f:<32}" + "".join(f"{row[m]:17.1%}" for m in methods))
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
