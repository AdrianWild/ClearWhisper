#!/usr/bin/env python3
"""Phase 5 check: lip reading accuracy, word timing and confidence.

Usage:
  tools/eval_lipreading.py data/grid/s1 data/grid/s4 data/real/clean data/real/no_audio \
      --out models/confidence_vsr.json --report docs/checks/lipreading_check.txt

Uses only the picture (sound is ignored even if present). Reference = the words of
the person on camera: for AMI clips, the speaker with the most words in the clip
(the importer chose their close-up camera); for GRID, all words.
Clips where the face is visible in < 50% of frames are skipped and counted.

Per-clip recognition results are cached in <folder>/.vsr_cache.jsonl, so refitting
or retuning timing doesn't re-run the model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.confidence import ConfidenceModel  # noqa: E402
from cwlib.face import main_track, mouth_crops, speaking_score, track_faces  # noqa: E402
from cwlib.vsr import VSR_FEATURES, LipReader, lip_read_track, span_words, vsr_word_features  # noqa: E402
from tools.eval_confidence import MEDIA, align_correct, ece  # noqa: E402
from tools.eval_timing import matched_pairs, summary  # noqa: E402


def reference(clip: Path) -> list[dict]:
    ref = json.loads(clip.with_suffix(".ref_words.json").read_text())
    if ref and "speaker" in ref[0]:
        main = Counter(w["speaker"] for w in ref).most_common(1)[0][0]
        ref = [w for w in ref if w["speaker"] == main]
    return ref


def collect(folder: Path, reader_holder: dict, max_clips: int) -> list[dict]:
    cache = folder / ".vsr_cache.jsonl"
    cached = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            cached[r["path"]] = r
    clips = sorted(f for f in folder.glob("*") if f.suffix.lower() in MEDIA
                   and f.with_suffix(".ref_words.json").exists())[:max_clips]
    recs = []
    for k, clip in enumerate(clips, 1):
        if clip.name in cached:
            recs.append(cached[clip.name])
            continue
        t = time.time()
        tracks, n, frames = track_faces(clip)
        m = main_track(tracks, n)
        cov = len(m.frames) / n if m else 0.0
        rec = {"path": clip.name, "clip": clip.stem, "condition": f"{folder.parent.name}/{folder.name}",
               "n_frames": n, "coverage": cov, "ref": reference(clip), "words": [], "x": []}
        if cov >= 0.5:
            if "r" not in reader_holder:
                reader_holder["r"] = LipReader()
            crops = mouth_crops(frames, m)
            motion = speaking_score(m, n)
            words = lip_read_track(reader_holder["r"], crops, motion)
            seen = np.zeros(n, dtype=bool)
            seen[np.array(m.frames)] = True
            rec["words"] = words
            rec["x"] = vsr_word_features(words, seen, motion)
        recs.append(rec)
        print(f"[{folder.name} {k}/{len(clips)}] {clip.stem}: coverage {cov:.0%}, {len(rec['words'])} words, "
              f"{time.time() - t:.0f}s", file=sys.stderr)
        cache.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--max-clips", type=int, default=100)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    holder: dict = {}
    recs = [r for f in args.folders for r in collect(f, holder, args.max_clips)]
    used = [r for r in recs if r["coverage"] >= 0.5]

    lines = ["Lip reading check (picture only), Auto-AVSR vsr_trlrs2lrs3vox2avsp_base", ""]
    # accuracy
    lines.append(f"  {'condition':<22}{'clips':>6}{'skipped':>8}{'WER':>8}{'words':>7}{'right':>7}")
    by = defaultdict(list)
    for r in recs:
        by[r["condition"]].append(r)
    for cond, rs in sorted(by.items()):
        u = [r for r in rs if r["coverage"] >= 0.5]
        errs = n_ref = 0
        flags_all = []
        for r in u:
            ref_text = " ".join(w["word"] for w in r["ref"])
            flags, e, n = align_correct([w["word"] for w in r["words"]], ref_text)
            r["flags"] = flags
            errs, n_ref = errs + e, n_ref + n
            flags_all += [f for f in flags if f is not None]
        wer = errs / max(1, n_ref)
        lines.append(f"  {cond:<22}{len(u):6d}{len(rs) - len(u):8d}{wer:8.1%}{len(flags_all):7d}"
                     f"{(np.mean(flags_all) if flags_all else float('nan')):7.1%}")

    # timing: retune lead/tail on GRID, report on everything
    def timing_errors(rs, lead, tail):
        ds, de = [], []
        for r in rs:
            ws = [dict(w) for w in r["words"]]
            if not ws:
                continue
            for win in sorted({w.get("window", 0) for w in ws}):
                sub = [w for w in ws if w.get("window", 0) == win]
                span_words(sub, sub[-1]["spike_end"] + 1.0, lead, tail)
            for h, ref, _ in matched_pairs(ws, r["ref"]):
                ds.append(h["start"] - ref["start"])
                de.append(h["end"] - ref["end"])
        return np.array(ds), np.array(de)

    grid = [r for r in used if "grid" in r["condition"]]
    best = None
    for lead in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        for tail in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5):
            ds, de = timing_errors(grid, lead, tail)
            if len(ds):
                score = np.median(np.abs(ds)) + np.median(np.abs(de))
                if best is None or score < best[0]:
                    best = (score, lead, tail)
    lines += ["", f"Word timing (matched words). Best spike->span setting on GRID: lead {best[1]}s, tail {best[2]}s"
              if best else "", ""]
    for cond, rs in sorted(by.items()):
        u = [r for r in rs if r["coverage"] >= 0.5]
        ds, de = timing_errors(u, best[1], best[2]) if best else (np.array([]), np.array([]))
        lines.append(f"  {cond}")
        lines.append(summary("start", ds))
        lines.append(summary("end", de))

    # confidence
    X, P, Y, C, F = [], [], [], [], []
    for r in used:
        for w, x, f in zip(r["words"], r["x"], r.get("flags", [])):
            if f is None:
                continue
            X.append(x)
            P.append(w["p_dec_mean"])
            Y.append(float(f))
            C.append(r["condition"])
            F.append(zlib.crc32(r["clip"].encode()) % 2 == 0)
    X, P, Y, F = np.array(X), np.array(P), np.array(Y), np.array(F)
    if len(Y) > 50:
        model = ConfidenceModel.fit(X[F], Y[F], features=VSR_FEATURES,
                                    meta={"fit_words": int(F.sum()), "data": [str(f) for f in args.folders]})
        if args.out:
            model.save(args.out)
        q = model.predict(X)
        lines += ["", "Confidence on held-out clips (ECE: 0 = honest)",
                  f"  {'condition':<22}{'words':>6}{'right':>7}{'raw':>7}{'model':>7}{'ECE raw':>9}{'ECE model':>10}"]
        for cond in sorted(set(C)) + ["ALL"]:
            mk = ~F & (np.array(C) == cond if cond != "ALL" else True)
            if mk.sum() == 0:
                continue
            lines.append(f"  {cond:<22}{mk.sum():6d}{Y[mk].mean():7.1%}{P[mk].mean():7.1%}{q[mk].mean():7.1%}"
                         f"{ece(P[mk], Y[mk]):9.3f}{ece(q[mk], Y[mk]):10.3f}")
        lines += ["", "Weights:"] + [f"  {n:<18}{c:+.3f}" for n, c in
                                     sorted(zip(VSR_FEATURES, model.coef), key=lambda t: -abs(t[1]))]
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
