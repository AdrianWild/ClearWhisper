#!/usr/bin/env python3
"""Phase 4 check: face tracking coverage and whether mouth movement shows who is talking.

For each video with <clip>.ref_words.json (word times of the person on camera):
  * coverage: share of frames where the main face was found
  * speaking AUC: how well the mouth-movement score separates frames where this
    person is talking (inside one of their words) from frames where they aren't.
    0.5 = no better than chance, 1.0 = perfect.
Also writes a debug video and a strip of mouth crops for the first few clips.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.face import FPS, main_track, mouth_crops, speaking_score, track_faces, write_debug_video  # noqa: E402
from tools.eval_confidence import MEDIA  # noqa: E402


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--max-clips", type=int, default=20)
    ap.add_argument("--debug-dir", type=Path, default=Path("data/debug/faces"))
    ap.add_argument("--debug-clips", type=int, default=2)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    args.debug_dir.mkdir(parents=True, exist_ok=True)

    lines = ["Face tracking check", "",
             f"  {'clip':<34}{'frames':>7}{'faces':>6}{'coverage':>9}{'mouth AUC':>11}{'ASD AUC':>9}"]
    covs, aucs, asd_aucs = [], [], []
    for folder in args.folders:
        clips = sorted(f for f in folder.glob("*") if f.suffix.lower() in MEDIA
                       and f.with_suffix(".ref_words.json").exists())[: args.max_clips]
        for k, clip in enumerate(clips):
            tracks, n, frames = track_faces(clip)
            m = main_track(tracks, n)
            if m is None:
                lines.append(f"  {folder.name + '/' + clip.stem:<34}{n:7d}{0:6d}{'0%':>9}{'-':>13}")
                covs.append(0.0)
                continue
            cov = len(m.frames) / max(1, n)
            ref = json.loads(clip.with_suffix(".ref_words.json").read_text())
            talking = np.zeros(n, dtype=bool)
            for w in ref:
                talking[int(w["start"] * FPS):int(np.ceil(w["end"] * FPS))] = True
            sc = speaking_score(m, n)
            ok = ~np.isnan(sc)
            a = auc(sc[ok & talking], sc[ok & ~talking])
            from cwlib.asr import has_audio_stream, load_audio
            from cwlib.light_asd import available, score_track
            if available() and has_audio_stream(clip):
                asd = score_track(m, frames, load_audio(clip), n)
                aok = ~np.isnan(asd)
                asd_auc = auc(asd[aok & talking], asd[aok & ~talking])
            else:
                asd_auc = float("nan")
            covs.append(cov)
            if not np.isnan(a):
                aucs.append(a)
            if not np.isnan(asd_auc):
                asd_aucs.append(asd_auc)
            lines.append(f"  {folder.name + '/' + clip.stem:<34}{n:7d}{len(tracks):6d}{cov:9.0%}{a:11.2f}{asd_auc:9.2f}")
            if k < args.debug_clips:
                crops = mouth_crops(frames, m)
                write_debug_video(args.debug_dir / f"{clip.stem}_debug.mp4", frames, tracks, crops)
            print(lines[-1], file=sys.stderr)
    asd_mean = f"{np.nanmean(asd_aucs):.2f}" if asd_aucs else "-"
    lines += ["", f"  mean coverage {np.mean(covs):.0%}   mean mouth AUC {np.nanmean(aucs):.2f}   mean Light-ASD AUC {asd_mean}"]
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
