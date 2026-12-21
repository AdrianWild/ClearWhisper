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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--model", default="small")
    ap.add_argument("--per-folder", type=int, default=12)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    model = load_model(args.model)
    conf = ConfidenceModel.load(ROOT / "models" / f"confidence_{args.model}.json")
    lines = [f"Quality gate check, Whisper {args.model}", "",
             f"  {'folder':<30}{'good':>7}{'poor':>7}{'no_sp':>7}   {'right in good':>14}{'right in poor':>14}"]
    for folder in args.folders:
        clips = sorted(f for f in folder.glob("*") if f.suffix.lower() in MEDIA
                       and f.with_suffix(".txt").exists() and has_audio_stream(f))[: args.per_folder]
        time = Counter()
        right = {"audio_good": [], "audio_poor": []}
        for clip in clips:
            audio = load_audio(clip)
            segs, _ = transcribe(model, audio, "en")
            words = [w for s in segs for w in s["words"]]
            probs = conf.predict(word_features(segs, audio)) if words else []
            for w, p in zip(words, probs):
                w["conf"] = float(p)
            regions = assess(audio, len(audio) / 16000, words)
            for r in regions:
                time[r["label"]] += r["end"] - r["start"]
            flags, _, _ = align_correct([w["word"] for w in words], clip.with_suffix(".txt").read_text())
            for w, f in zip(words, flags):
                if f is None:
                    continue
                mid = (w["start"] + w["end"]) / 2
                lab = next((r["label"] for r in regions if r["start"] <= mid < r["end"]), None)
                if lab in right:
                    right[lab].append(f)
            print(f"[{folder.name}] {clip.name}", file=sys.stderr)
        tot = sum(time.values()) or 1
        rg = f"{np.mean(right['audio_good']):.1%} ({len(right['audio_good'])})" if right["audio_good"] else "-"
        rp = f"{np.mean(right['audio_poor']):.1%} ({len(right['audio_poor'])})" if right["audio_poor"] else "-"
        lines.append(f"  {str(folder):<30}{time['audio_good'] / tot:7.0%}{time['audio_poor'] / tot:7.0%}"
                     f"{time['no_speech'] / tot:7.0%}   {rg:>14}{rp:>14}")
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
