#!/usr/bin/env python3
"""Phase 6 check: does combining audio and lip reading beat either alone?

Usage: tools/eval_fusion.py data/grid_noisy/babble_-5dB data/grid_noisy/babble_+0dB data/real/poor_audio ...

For each labelled clip: audio words (+ quality regions) and lip words are computed
once and cached in <folder>/.fusion_cache.jsonl. Then reports words wrong (WER) for
audio only, lips only, and fused, and how honest the fused confidence is (ECE).
Fusion thresholds are swept on GRID s1 clips and reported on the rest.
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
from cwlib.asr import has_audio_stream  # noqa: E402
from cwlib.fusion import fuse  # noqa: E402
from cwlib.pipeline import Models, audio_path  # noqa: E402
from tools.eval_confidence import MEDIA, align_correct, ece  # noqa: E402


def lip_cache_index() -> dict:
    """Lip-reading results from tools/eval_lipreading.py, keyed by video identity.
    AMI clean/ and poor_audio/ clips share the same video; noisy GRID clips are
    named <talker>_<id> after their source in data/grid/<talker>/<id>.mpg."""
    idx = {}
    for cache in ROOT.glob("data/**/.vsr_cache.jsonl"):
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            stem = Path(r["path"]).stem
            key = f"{cache.parent.name}_{stem}" if cache.parent.parent.name == "grid" else stem
            idx[key] = r
    return idx


def collect(folder: Path, models: Models, max_clips: int, lips_idx: dict) -> list[dict]:
    cache = folder / ".fusion_cache.jsonl"
    cached = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            cached[r["path"]] = r
    clips = sorted(f for f in folder.glob("*") if f.suffix.lower() in MEDIA
                   and f.with_suffix(".txt").exists() and has_audio_stream(f))[:max_clips]
    recs = []
    for k, clip in enumerate(clips, 1):
        lr = lips_idx.get(clip.stem)
        if clip.name in cached:
            r = cached[clip.name]
        else:
            aw, regions, info, _ = audio_path(clip, models, "en")
            r = {"path": clip.name, "clip": clip.stem, "condition": f"{folder.parent.name}/{folder.name}",
                 "ref": clip.with_suffix(".txt").read_text(), "audio": aw, "regions": regions}
            print(f"[{folder.name} {k}/{len(clips)}] {clip.stem}: {len(aw)} audio words", file=sys.stderr)
        recs.append(r)
        if clip.name not in cached:
            cache.write_text("".join(json.dumps(x) + "\n" for x in recs))
        # lip words: from the lip-reading cache, confidence from the current lip model
        lips = []
        if lr and lr.get("words"):
            conf = models.lip_conf()
            q = conf.predict(lr["x"]) if conf else [w["p_dec_mean"] for w in lr["words"]]
            lips = [{"word": w["word"], "start": w["start"], "end": w["end"], "confidence": float(c),
                     "source": "lips"} for w, c in zip(lr["words"], q)]
        r["lips"] = lips
        r["has_lips"] = lr is not None and lr.get("coverage", 0) >= 0.5
    return recs


def score(recs, which, **kw):
    errs = n = 0
    conf, right = [], []
    for r in recs:
        if which == "audio":
            words = r["audio"]
        elif which == "lips":
            words = r["lips"]
        else:
            words, _ = fuse(r["audio"], r["lips"], r["regions"], **kw)
        flags, e, nr = align_correct([w["word"] for w in words], r["ref"])
        errs, n = errs + e, n + nr
        for w, f in zip(words, flags):
            if f is not None:
                conf.append(w["confidence"])
                right.append(float(f))
    return errs / max(1, n), np.array(conf), np.array(right)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--model", default="small")
    ap.add_argument("--max-clips", type=int, default=100)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    models = Models(whisper_size=args.model)
    lips_idx = lip_cache_index()
    recs = [r for f in args.folders for r in collect(f, models, args.max_clips, lips_idx)]
    print(f"{sum(r['has_lips'] for r in recs)} of {len(recs)} clips have lip-reading results", file=sys.stderr)

    by = defaultdict(list)
    for r in recs:
        by[r["condition"]].append(r)
    lines = [f"Fusion check, Whisper {args.model}. No tuned settings (source choice by expected net gain).", "",
             f"  {'condition':<26}{'clips':>6}{'WER audio':>11}{'WER lips':>10}{'WER fused':>11}"
             f"{'ECE audio':>11}{'ECE fused':>11}"]
    for cond in sorted(by) + ["ALL"]:
        rs = recs if cond == "ALL" else by[cond]
        wa, ca, ya = score(rs, "audio")
        wl, _, _ = score(rs, "lips")
        wf, cf, yf = score(rs, "fused")
        lines.append(f"  {cond:<26}{len(rs):6d}{wa:11.1%}{wl:10.1%}{wf:11.1%}"
                     f"{(ece(ca, ya) if len(ya) else float('nan')):11.3f}{(ece(cf, yf) if len(yf) else float('nan')):11.3f}")

    # sync check: genuine clips vs. 'dubbed' ones (sound words from another clip)
    lines += ["", "Sync check (low_agreement flags), clips with lip words:",
              f"  {'condition':<26}{'clips':>6}{'genuine flagged':>17}{'dubbed flagged':>16}"]
    for cond in sorted(by):
        rs = [r for r in by[cond] if r["lips"]]
        if len(rs) < 4:
            continue
        real = np.mean([bool(fuse(r["audio"], r["lips"], r["regions"])[1]) for r in rs])
        fake = np.mean([bool(fuse(rs[(i + 3) % len(rs)]["audio"], r["lips"], r["regions"])[1])
                        for i, r in enumerate(rs)])
        lines.append(f"  {cond:<26}{len(rs):6d}{real:17.0%}{fake:16.0%}")
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
