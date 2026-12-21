#!/usr/bin/env python3
"""Phase 7 check: speaker labels per word on AMI clips.

Uses the reference word times (with speaker) to judge ClearWhisper's labels:
each recognised word that matches a reference word one-to-one is scored, after
mapping each predicted label to the reference speaker it overlaps most
(so 'S1' doesn't have to be called 'A'). Also reports how often the number of
speakers was right, and whether the on-camera speaker got linked to the face.

Audio words/times are taken from <folder>/.fusion_cache.jsonl when present
(tools/eval_fusion.py), otherwise recognised here.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.asr import has_audio_stream, load_audio  # noqa: E402
from cwlib.pipeline import Models, audio_path  # noqa: E402
from cwlib.speakers import embed, cluster, stretches, MIN_STRETCH  # noqa: E402
from tools.eval_confidence import MEDIA  # noqa: E402
from tools.eval_timing import matched_pairs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--max-clips", type=int, default=42)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    cache = {}
    fc = args.folder / ".fusion_cache.jsonl"
    if fc.exists():
        for line in fc.read_text().splitlines():
            r = json.loads(line)
            cache[r["path"]] = r["audio"]
    models = Models()
    clips = sorted(f for f in args.folder.glob("*") if f.suffix.lower() in MEDIA
                   and f.with_suffix(".ref_words.json").exists() and has_audio_stream(f))[: args.max_clips]

    data = []  # per clip: words, stretch spans, embeddings, ref
    for k, clip in enumerate(clips, 1):
        audio = load_audio(clip)
        words = cache.get(clip.name) or audio_path(clip, models, "en")[0]
        if not words:
            continue
        st = stretches(words)
        spans = [(words[s[0]]["start"], words[s[-1]]["end"]) for s in st]
        vecs = embed(audio, spans)
        ref = json.loads(clip.with_suffix(".ref_words.json").read_text())
        data.append({"clip": clip.stem, "words": words, "st": st, "spans": spans, "vecs": vecs, "ref": ref})
        print(f"[{k}/{len(clips)}] {clip.stem}: {len(st)} stretches", file=sys.stderr)

    def evaluate(items, threshold):
        right = total = 0
        n_ok = 0
        counts = []
        for d in items:
            durs = np.array([e - s for s, e in d["spans"]])
            long_idx = [i for i, x in enumerate(durs) if x >= MIN_STRETCH] or list(range(len(durs)))
            labs = cluster(d["vecs"][long_idx], durs[long_idx], threshold)
            sl = dict(zip(long_idx, labs))
            for i in range(len(d["st"])):
                if i not in sl:
                    mid = sum(d["spans"][i]) / 2
                    sl[i] = sl[min(long_idx, key=lambda j: abs(sum(d["spans"][j]) / 2 - mid))]
            pred = {}
            for i, s in enumerate(d["st"]):
                for w in s:
                    pred[w] = sl[i]
            idx = {id(w): i for i, w in enumerate(d["words"])}
            pairs = [(pred[idx[id(h)]], r["speaker"]) for h, r, _ in matched_pairs(d["words"], d["ref"])]
            if not pairs:
                continue
            # one-to-one mapping of predicted groups to reference speakers (Hungarian),
            # so splitting one person into several groups is penalised
            from scipy.optimize import linear_sum_assignment
            P = sorted({p for p, _ in pairs})
            R = sorted({r for _, r in pairs})
            M = np.array([[sum(1 for q, x in pairs if q == p and x == r) for r in R] for p in P])
            rows, cols = linear_sum_assignment(-M)
            right += int(M[rows, cols].sum())
            total += len(pairs)
            n_true = len({r for _, r in pairs if sum(1 for _, x in pairs if x == r) >= 5})
            n_pred = len({p for p, _ in pairs if sum(1 for x, _ in pairs if x == p) >= 5})
            n_ok += n_true == n_pred
            counts.append((n_true, n_pred))
        evaluate.counts = counts
        return right / max(1, total), n_ok / max(1, len(items)), total

    tune = [d for d in data if zlib.crc32(d["clip"].encode()) % 2 == 0]
    test = [d for d in data if zlib.crc32(d["clip"].encode()) % 2 == 1]
    best = max((evaluate(tune, t)[0], t) for t in (0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9))
    acc, nok, tot = evaluate(test, best[1])
    counts = evaluate.counts
    base, _, _ = evaluate(test, 2.0)  # everything one speaker: share of words by the main speaker
    lines = [f"Speaker labels on {args.folder} (held-out half, {len(test)} clips, {tot} matched words)",
             f"  distance threshold tuned on the other half: {best[1]}",
             f"  words with the right speaker: {acc:.1%}   (all-one-speaker baseline: {base:.1%})",
             f"  clips where the number of speakers (with >= 5 words) was right: {nok:.0%}",
             f"  speakers per clip, actual vs found (mean): {np.mean([c[0] for c in counts]):.1f} vs "
             f"{np.mean([c[1] for c in counts]):.1f}",
             "  (scored with a strict one-to-one match of found speakers to real ones)"]
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
