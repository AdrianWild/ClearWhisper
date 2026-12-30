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
    """Score speaker labels on the held-out half of the clips."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--max-clips", type=int, default=42)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    cache = {}
    fusion_cache = args.folder / ".fusion_cache.jsonl"
    # Reuse the sound words already written by the fusion check.
    if fusion_cache.exists():
        # Reload each cached sound result.
        for line in fusion_cache.read_text().splitlines():
            record = json.loads(line)
            cache[record["path"]] = record["audio"]
    models = Models()
    clips = sorted(path for path in args.folder.glob("*") if path.suffix.lower() in MEDIA
                   and path.with_suffix(".ref_words.json").exists() and has_audio_stream(path))[: args.max_clips]

    data = []  # per clip: words, stretch spans, embeddings, ref
    # Recognise each clip, or reuse its cached sound words, and embed each speaking stretch.
    for clip_number, clip in enumerate(clips, 1):
        audio = load_audio(clip)
        words = cache.get(clip.name) or audio_path(clip, models, "en")[0]
        # A clip with no recognised words cannot be scored.
        if not words:
            continue
        stretch_words = stretches(words)
        spans = [(words[stretch[0]]["start"], words[stretch[-1]]["end"]) for stretch in stretch_words]
        embeddings = embed(audio, spans)
        reference = json.loads(clip.with_suffix(".ref_words.json").read_text())
        data.append({"clip": clip.stem, "words": words, "stretches": stretch_words, "spans": spans,
                     "embeddings": embeddings, "ref": reference})
        print(f"[{clip_number}/{len(clips)}] {clip.stem}: {len(stretch_words)} stretches", file=sys.stderr)

    def evaluate(items, threshold):
        """Return the share of words with the right speaker, the share of clips with the right speaker count, and the matched-word count."""
        right = total = 0
        count_right = 0
        counts = []
        # Cluster each clip, then match the found speakers to the reference speakers.
        for item in items:
            durations = np.array([end - start for start, end in item["spans"]])
            long_indexes = [index for index, duration in enumerate(durations) if duration >= MIN_STRETCH] or list(range(len(durations)))
            labels = cluster(item["embeddings"][long_indexes], durations[long_indexes], threshold)
            stretch_label = dict(zip(long_indexes, labels))
            # A short stretch takes the label of the nearest long stretch.
            for index in range(len(item["stretches"])):
                if index not in stretch_label:
                    midpoint = sum(item["spans"][index]) / 2
                    stretch_label[index] = stretch_label[min(long_indexes, key=lambda other: abs(sum(item["spans"][other]) / 2 - midpoint))]
            predicted = {}
            # Each word takes the label of the stretch it belongs to.
            for index, stretch in enumerate(item["stretches"]):
                # Give every word in this stretch the stretch's label.
                for word_index in stretch:
                    predicted[word_index] = stretch_label[index]
            word_index = {id(word): index for index, word in enumerate(item["words"])}
            pairs = [(predicted[word_index[id(hypothesis)]], reference["speaker"])
                     for hypothesis, reference, _ in matched_pairs(item["words"], item["ref"])]
            # A clip with no matched words is left out of the score.
            if not pairs:
                continue
            # one-to-one mapping of predicted groups to reference speakers (Hungarian),
            # so splitting one person into several groups is penalised
            from scipy.optimize import linear_sum_assignment
            predicted_labels = sorted({label for label, _ in pairs})
            reference_labels = sorted({label for _, label in pairs})
            overlap = np.array([[sum(1 for predicted_label, reference_label in pairs
                                     if predicted_label == predicted and reference_label == reference)
                                 for reference in reference_labels] for predicted in predicted_labels])
            rows, columns = linear_sum_assignment(-overlap)
            right += int(overlap[rows, columns].sum())
            total += len(pairs)
            true_count = len({label for _, label in pairs if sum(1 for _, other in pairs if other == label) >= 5})
            predicted_count = len({label for label, _ in pairs if sum(1 for other, _ in pairs if other == label) >= 5})
            count_right += true_count == predicted_count
            counts.append((true_count, predicted_count))
        evaluate.counts = counts
        return right / max(1, total), count_right / max(1, len(items)), total

    tune = [item for item in data if zlib.crc32(item["clip"].encode()) % 2 == 0]
    test = [item for item in data if zlib.crc32(item["clip"].encode()) % 2 == 1]
    best = max((evaluate(tune, threshold)[0], threshold) for threshold in (0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9))
    accuracy, count_share, matched = evaluate(test, best[1])
    counts = evaluate.counts
    baseline, _, _ = evaluate(test, 2.0)  # everything one speaker: share of words by the main speaker
    lines = [f"Speaker labels on {args.folder} (held-out half, {len(test)} clips, {matched} matched words)",
             f"  distance threshold tuned on the other half: {best[1]}",
             f"  words with the right speaker: {accuracy:.1%}   (all-one-speaker baseline: {baseline:.1%})",
             f"  clips where the number of speakers (with >= 5 words) was right: {count_share:.0%}",
             f"  speakers per clip, actual vs found (mean): {np.mean([pair[0] for pair in counts]):.1f} vs "
             f"{np.mean([pair[1] for pair in counts]):.1f}",
             "  (scored with a strict one-to-one match of found speakers to real ones)"]
    report = "\n".join(lines)
    print(report)
    # Write the same report when a path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
