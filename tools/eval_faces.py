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


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Return how well the scores rank talking frames above silent frames. 0.5 is chance."""
    # An empty side cannot be ranked.
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    scores = np.concatenate([positive, negative])
    ranks = scores.argsort().argsort() + 1
    return float((ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2)
                 / (len(positive) * len(negative)))


def main() -> None:
    """Print face coverage and speaking scores for each labelled video."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--max-clips", type=int, default=20)
    parser.add_argument("--debug-dir", type=Path, default=Path("data/debug/faces"))
    parser.add_argument("--debug-clips", type=int, default=2)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    args.debug_dir.mkdir(parents=True, exist_ok=True)

    lines = ["Face tracking check", "",
             f"  {'clip':<34}{'frames':>7}{'faces':>6}{'coverage':>9}{'mouth AUC':>11}{'ASD AUC':>9}"]
    coverages, mouth_aucs, speaker_aucs = [], [], []
    # Each folder contributes up to --max-clips videos that have reference word times.
    for folder in args.folders:
        clips = sorted(path for path in folder.glob("*") if path.suffix.lower() in MEDIA
                       and path.with_suffix(".ref_words.json").exists())[: args.max_clips]
        # Score the main face of each clip.
        for clip_index, clip in enumerate(clips):
            tracks, frame_count, frames = track_faces(clip)
            main_face = main_track(tracks, frame_count)
            # A clip with no main face has zero coverage.
            if main_face is None:
                lines.append(f"  {folder.name + '/' + clip.stem:<34}{frame_count:7d}{0:6d}{'0%':>9}{'-':>13}")
                coverages.append(0.0)
                continue
            coverage = len(main_face.frames) / max(1, frame_count)
            reference = json.loads(clip.with_suffix(".ref_words.json").read_text())
            talking = np.zeros(frame_count, dtype=bool)
            # A frame inside a reference word is a talking frame.
            for word in reference:
                talking[int(word["start"] * FPS):int(np.ceil(word["end"] * FPS))] = True
            mouth_scores = speaking_score(main_face, frame_count)
            mouth_known = ~np.isnan(mouth_scores)
            mouth_auc = auc(mouth_scores[mouth_known & talking], mouth_scores[mouth_known & ~talking])
            from cwlib.asr import has_audio_stream, load_audio
            from cwlib.light_asd import available, score_track
            # The speaker model is scored only when its weights and the clip's sound are both present.
            if available() and has_audio_stream(clip):
                speaker_scores = score_track(main_face, frames, load_audio(clip), frame_count)
                speaker_known = ~np.isnan(speaker_scores)
                speaker_auc = auc(speaker_scores[speaker_known & talking], speaker_scores[speaker_known & ~talking])
            else:
                speaker_auc = float("nan")
            coverages.append(coverage)
            # A missing score is left out of the mean.
            if not np.isnan(mouth_auc):
                mouth_aucs.append(mouth_auc)
            if not np.isnan(speaker_auc):
                speaker_aucs.append(speaker_auc)
            lines.append(f"  {folder.name + '/' + clip.stem:<34}{frame_count:7d}{len(tracks):6d}"
                         f"{coverage:9.0%}{mouth_auc:11.2f}{speaker_auc:9.2f}")
            # The first few clips also get a debug video.
            if clip_index < args.debug_clips:
                crops = mouth_crops(frames, main_face)
                write_debug_video(args.debug_dir / f"{clip.stem}_debug.mp4", frames, tracks, crops)
            print(lines[-1], file=sys.stderr)
    speaker_mean = f"{np.nanmean(speaker_aucs):.2f}" if speaker_aucs else "-"
    lines += ["", f"  mean coverage {np.mean(coverages):.0%}   mean mouth AUC {np.nanmean(mouth_aucs):.2f}"
              f"   mean Light-ASD AUC {speaker_mean}"]
    report = "\n".join(lines)
    print(report)
    # Write the same table when a report path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
