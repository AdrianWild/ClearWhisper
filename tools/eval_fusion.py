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
    index = {}
    # Each lip-reading cache sits beside the clips it scored.
    for cache in ROOT.glob("data/**/.vsr_cache.jsonl"):
        # Read each cached lip-reading result.
        for line in cache.read_text().splitlines():
            record = json.loads(line)
            stem = Path(record["path"]).stem
            # A GRID clip is keyed by talker and clip id, because noisy copies reuse the id.
            key = f"{cache.parent.name}_{stem}" if cache.parent.parent.name == "grid" else stem
            index[key] = record
    return index


def collect(folder: Path, models: Models, max_clips: int, lips_index: dict) -> list[dict]:
    """Return the sound words and lip words for each labelled clip, reusing the fusion cache."""
    cache = folder / ".fusion_cache.jsonl"
    cached = {}
    # Reload earlier sound results so an unchanged clip is not recognised again.
    if cache.exists():
        # Reload each cached sound result.
        for line in cache.read_text().splitlines():
            record = json.loads(line)
            cached[record["path"]] = record
    clips = sorted(path for path in folder.glob("*") if path.suffix.lower() in MEDIA
                   and path.with_suffix(".txt").exists() and has_audio_stream(path))[:max_clips]
    records = []
    # Recognise each clip, or reuse the cached sound words, then attach the lip words.
    for clip_number, clip in enumerate(clips, 1):
        lip_record = lips_index.get(clip.stem)
        # A cached clip keeps its sound words.
        if clip.name in cached:
            record = cached[clip.name]
        else:
            audio_words, regions, info, _ = audio_path(clip, models, "en")
            record = {"path": clip.name, "clip": clip.stem, "condition": f"{folder.parent.name}/{folder.name}",
                      "ref": clip.with_suffix(".txt").read_text(), "audio": audio_words, "regions": regions}
            print(f"[{folder.name} {clip_number}/{len(clips)}] {clip.stem}: {len(audio_words)} audio words", file=sys.stderr)
        records.append(record)
        # A newly recognised clip is written to the cache straight away.
        if clip.name not in cached:
            cache.write_text("".join(json.dumps(item) + "\n" for item in records))
        # lip words: from the lip-reading cache, confidence from the current lip model
        lips = []
        if lip_record and lip_record.get("words"):
            confidence = models.lip_conf()
            probabilities = confidence.predict(lip_record["x"]) if confidence else [word["p_dec_mean"] for word in lip_record["words"]]
            lips = [{"word": word["word"], "start": word["start"], "end": word["end"], "confidence": float(probability),
                     "source": "lips"} for word, probability in zip(lip_record["words"], probabilities)]
        record["lips"] = lips
        record["has_lips"] = lip_record is not None and lip_record.get("coverage", 0) >= 0.5
    return records


def score(records, which, **options):
    """Return the words-wrong rate, the confidences, and the correct flags for one word source."""
    errors = reference_words = 0
    confidences, correct = [], []
    # Score each clip with sound words, lip words, or the fused words.
    for record in records:
        if which == "audio":
            words = record["audio"]
        elif which == "lips":
            words = record["lips"]
        else:
            words, _ = fuse(record["audio"], record["lips"], record["regions"], **options)
        flags, clip_errors, clip_words = align_correct([word["word"] for word in words], record["ref"])
        errors, reference_words = errors + clip_errors, reference_words + clip_words
        # Only words that aligned are used for the confidence score.
        for word, flag in zip(words, flags):
            if flag is not None:
                confidences.append(word["confidence"])
                correct.append(float(flag))
    return errors / max(1, reference_words), np.array(confidences), np.array(correct)


def main() -> None:
    """Report words wrong and calibration for sound, lips, and the fused transcript."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--model", default="small")
    parser.add_argument("--max-clips", type=int, default=100)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    models = Models(whisper_size=args.model)
    lips_index = lip_cache_index()
    records = [record for folder in args.folders for record in collect(folder, models, args.max_clips, lips_index)]
    print(f"{sum(record['has_lips'] for record in records)} of {len(records)} clips have lip-reading results", file=sys.stderr)

    by_condition = defaultdict(list)
    # Group the clips by the folder they came from.
    for record in records:
        by_condition[record["condition"]].append(record)
    lines = [f"Fusion check, Whisper {args.model}. No tuned settings (source choice by expected net gain).", "",
             f"  {'condition':<26}{'clips':>6}{'WER audio':>11}{'WER lips':>10}{'WER fused':>11}"
             f"{'ECE audio':>11}{'ECE fused':>11}"]
    # Report each condition, then all clips together.
    for condition in sorted(by_condition) + ["ALL"]:
        group = records if condition == "ALL" else by_condition[condition]
        audio_error, audio_confidence, audio_correct = score(group, "audio")
        lip_error, _, _ = score(group, "lips")
        fused_error, fused_confidence, fused_correct = score(group, "fused")
        lines.append(f"  {condition:<26}{len(group):6d}{audio_error:11.1%}{lip_error:10.1%}{fused_error:11.1%}"
                     f"{(ece(audio_confidence, audio_correct) if len(audio_correct) else float('nan')):11.3f}"
                     f"{(ece(fused_confidence, fused_correct) if len(fused_correct) else float('nan')):11.3f}")

    # sync check: genuine clips vs. 'dubbed' ones (sound words from another clip)
    lines += ["", "Sync check (low_agreement flags), clips with lip words:",
              f"  {'condition':<26}{'clips':>6}{'genuine flagged':>17}{'dubbed flagged':>16}"]
    # Each condition with enough lip-read clips is checked for a mismatch flag.
    for condition in sorted(by_condition):
        group = [record for record in by_condition[condition] if record["lips"]]
        # A condition with fewer than four lip-read clips is too small for the sync check.
        if len(group) < 4:
            continue
        genuine = np.mean([bool(fuse(record["audio"], record["lips"], record["regions"])[1]) for record in group])
        dubbed = np.mean([bool(fuse(group[(index + 3) % len(group)]["audio"], record["lips"], record["regions"])[1])
                          for index, record in enumerate(group)])
        lines.append(f"  {condition:<26}{len(group):6d}{genuine:17.0%}{dubbed:16.0%}")
    report = "\n".join(lines)
    print(report)
    # Write the same report when a path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
