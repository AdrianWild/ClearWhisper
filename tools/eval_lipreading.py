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
    """Return the reference words of the person on camera."""
    words = json.loads(clip.with_suffix(".ref_words.json").read_text())
    # AMI references name a speaker. Keep only the speaker with the most words.
    if words and "speaker" in words[0]:
        main = Counter(word["speaker"] for word in words).most_common(1)[0][0]
        words = [word for word in words if word["speaker"] == main]
    return words


def collect(folder: Path, reader_holder: dict, max_clips: int) -> list[dict]:
    """Read the lips of each clip, reusing the cache when the clip was already read."""
    cache = folder / ".vsr_cache.jsonl"
    cached = {}
    # Reload earlier lip-reading results so an unchanged clip is not read again.
    if cache.exists():
        # Reload each cached lip-reading result.
        for line in cache.read_text().splitlines():
            record = json.loads(line)
            cached[record["path"]] = record
    clips = sorted(path for path in folder.glob("*") if path.suffix.lower() in MEDIA
                   and path.with_suffix(".ref_words.json").exists())[:max_clips]
    records = []
    # Read each clip, or reuse the cached result.
    for clip_number, clip in enumerate(clips, 1):
        # A cached clip is reused as it was written.
        if clip.name in cached:
            records.append(cached[clip.name])
            continue
        started = time.time()
        tracks, frame_count, frames = track_faces(clip)
        main_face = main_track(tracks, frame_count)
        coverage = len(main_face.frames) / frame_count if main_face else 0.0
        record = {"path": clip.name, "clip": clip.stem, "condition": f"{folder.parent.name}/{folder.name}",
                  "n_frames": frame_count, "coverage": coverage, "ref": reference(clip), "words": [], "x": []}
        # Lips are read only when the face is visible in at least half the frames.
        if coverage >= 0.5:
            # The lip reader is loaded once, on the first clip that needs it.
            if "reader" not in reader_holder:
                reader_holder["reader"] = LipReader()
            crops = mouth_crops(frames, main_face)
            motion = speaking_score(main_face, frame_count)
            words = lip_read_track(reader_holder["reader"], crops, motion)
            seen = np.zeros(frame_count, dtype=bool)
            seen[np.array(main_face.frames)] = True
            record["words"] = words
            record["x"] = vsr_word_features(words, seen, motion)
        records.append(record)
        print(f"[{folder.name} {clip_number}/{len(clips)}] {clip.stem}: coverage {coverage:.0%}, {len(record['words'])} words, "
              f"{time.time() - started:.0f}s", file=sys.stderr)
        cache.write_text("".join(json.dumps(item) + "\n" for item in records))
    return records


def main() -> None:
    """Score lip reading, retune the word spans, and fit the lip confidence model."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--max-clips", type=int, default=100)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    holder: dict = {}
    records = [record for folder in args.folders for record in collect(folder, holder, args.max_clips)]
    used = [record for record in records if record["coverage"] >= 0.5]

    lines = ["Lip reading check (picture only), Auto-AVSR vsr_trlrs2lrs3vox2avsp_base", ""]
    # accuracy
    lines.append(f"  {'condition':<22}{'clips':>6}{'skipped':>8}{'WER':>8}{'words':>7}{'right':>7}")
    by_condition = defaultdict(list)
    # Group every clip, including those skipped for low coverage.
    for record in records:
        by_condition[record["condition"]].append(record)
    # Score each condition on the clips whose face was visible enough.
    for condition, group in sorted(by_condition.items()):
        usable = [record for record in group if record["coverage"] >= 0.5]
        errors = reference_words = 0
        flags_all = []
        # Align each usable clip's lip words to its reference.
        for record in usable:
            reference_text = " ".join(word["word"] for word in record["ref"])
            flags, clip_errors, clip_words = align_correct([word["word"] for word in record["words"]], reference_text)
            record["flags"] = flags
            errors, reference_words = errors + clip_errors, reference_words + clip_words
            flags_all += [flag for flag in flags if flag is not None]
        word_error = errors / max(1, reference_words)
        lines.append(f"  {condition:<22}{len(usable):6d}{len(group) - len(usable):8d}{word_error:8.1%}{len(flags_all):7d}"
                     f"{(np.mean(flags_all) if flags_all else float('nan')):7.1%}")

    # timing: retune lead/tail on GRID, report on everything
    def timing_errors(group, lead, tail):
        """Return the start and end errors after the word spans are rebuilt with this lead and tail."""
        start_errors, end_errors = [], []
        # Rebuild each clip's word spans, then compare the matched words.
        for record in group:
            words = [dict(word) for word in record["words"]]
            # A clip with no lip words has no timing error to measure.
            if not words:
                continue
            # Each lip-reading window gets its own span, ending just after its last spike.
            for window in sorted({word.get("window", 0) for word in words}):
                window_words = [word for word in words if word.get("window", 0) == window]
                span_words(window_words, window_words[-1]["spike_end"] + 1.0, lead, tail)
            # Measure the start and end error of each matched word.
            for hypothesis, reference_word, _ in matched_pairs(words, record["ref"]):
                start_errors.append(hypothesis["start"] - reference_word["start"])
                end_errors.append(hypothesis["end"] - reference_word["end"])
        return np.array(start_errors), np.array(end_errors)

    grid = [record for record in used if "grid" in record["condition"]]
    best = None
    # Try each lead and tail, and keep the pair with the smallest median error on GRID.
    for lead in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        # Score this lead with each tail.
        for tail in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5):
            start_errors, end_errors = timing_errors(grid, lead, tail)
            if len(start_errors):
                score = np.median(np.abs(start_errors)) + np.median(np.abs(end_errors))
                if best is None or score < best[0]:
                    best = (score, lead, tail)
    lines += ["", f"Word timing (matched words). Best spike->span setting on GRID: lead {best[1]}s, tail {best[2]}s"
              if best else "", ""]
    # Report the timing error of each condition with the chosen lead and tail.
    for condition, group in sorted(by_condition.items()):
        usable = [record for record in group if record["coverage"] >= 0.5]
        start_errors, end_errors = timing_errors(usable, best[1], best[2]) if best else (np.array([]), np.array([]))
        lines.append(f"  {condition}")
        lines.append(summary("start", start_errors))
        lines.append(summary("end", end_errors))

    # confidence
    features, raw, correct, conditions, fit_mask = [], [], [], [], []
    # Collect the aligned lip words, their features, and whether the clip is in the fit half.
    for record in used:
        # Collect each aligned lip word and its features.
        for word, feature, flag in zip(record["words"], record["x"], record.get("flags", [])):
            # An unaligned word is left out of the confidence fit.
            if flag is None:
                continue
            features.append(feature)
            raw.append(word["p_dec_mean"])
            correct.append(float(flag))
            conditions.append(record["condition"])
            fit_mask.append(zlib.crc32(record["clip"].encode()) % 2 == 0)
    features, raw, correct, fit_mask = np.array(features), np.array(raw), np.array(correct), np.array(fit_mask)
    # The confidence model is fitted only when there are enough scored words.
    if len(correct) > 50:
        model = ConfidenceModel.fit(features[fit_mask], correct[fit_mask], features=VSR_FEATURES,
                                    meta={"fit_words": int(fit_mask.sum()), "data": [str(folder) for folder in args.folders]})
        # Save the fitted model when an output path was given.
        if args.out:
            model.save(args.out)
        predicted = model.predict(features)
        lines += ["", "Confidence on held-out clips (ECE: 0 = honest)",
                  f"  {'condition':<22}{'words':>6}{'right':>7}{'raw':>7}{'model':>7}{'ECE raw':>9}{'ECE model':>10}"]
        # Report each condition, then all held-out words together.
        for condition in sorted(set(conditions)) + ["ALL"]:
            held_out = ~fit_mask & (np.array(conditions) == condition if condition != "ALL" else True)
            # A condition with no held-out words is left out.
            if held_out.sum() == 0:
                continue
            lines.append(f"  {condition:<22}{held_out.sum():6d}{correct[held_out].mean():7.1%}{raw[held_out].mean():7.1%}"
                         f"{predicted[held_out].mean():7.1%}"
                         f"{ece(raw[held_out], correct[held_out]):9.3f}{ece(predicted[held_out], correct[held_out]):10.3f}")
        lines += ["", "Weights:"] + [f"  {name:<18}{weight:+.3f}" for name, weight in
                                     sorted(zip(VSR_FEATURES, model.coef), key=lambda item: -abs(item[1]))]
    report = "\n".join(lines)
    print(report)
    # Write the same report when a path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
