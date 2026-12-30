#!/usr/bin/env python3
"""Check how well ClearWhisper's word confidence matches reality, and fit a calibration.

Input: a folder of labelled clips. Any media file (video or audio) with a sibling
.txt holding the correct transcript, e.g.  data/real/interview1.mp4 + interview1.txt.
Sub-folders are reported separately as "conditions" (e.g. clean/, babble_-5dB/).

For every recognised word we record its raw confidence and whether it was right
(aligned to the reference by minimum edit distance). Then:
  * reliability table: in each confidence band, how often words were actually right
  * ECE (expected calibration error): average gap between stated confidence and
    actual accuracy, weighted by words per band. 0 = perfectly honest.
  * fit Platt scaling (sigmoid(a*logit(p)+b)) on half the clips, test on the other
    half, write calibration.json for `clearwhisper.py --calibration`.

Clips are split into fit/test halves by file name, so the same sentence under
different noise conditions always lands in the same half.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clearwhisper import apply_calibration, has_audio_stream, load_model, transcribe_words  # noqa: E402

MEDIA = {".wav", ".mp3", ".m4a", ".aiff", ".flac", ".ogg", ".mp4", ".mov", ".mkv", ".webm", ".avi", ".mpg", ".m4v"}


DIGITS = "zero one two three four five six seven eight nine".split()


def norm_tokens(text: str) -> list[str]:
    """Return the words used for scoring: lowercase, punctuation removed, single digits spelled out."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    text = re.sub(r"(?<=[a-z])(?=[0-9])|(?<=[0-9])(?=[a-z])", " ", text)  # "f2" -> "f 2"
    tokens = [token.strip("'") for token in text.split() if token.strip("'")]
    # Single digits to words, so "F2" matches a reference "f two". Longer numbers are left alone.
    return [DIGITS[int(token)] if len(token) == 1 and token.isdigit() else token for token in tokens]


def align_correct(hyp_words: list[str], ref_text: str) -> tuple[list[bool], int, int]:
    """Return (correct flag per hyp word, edit errors, reference length)."""
    reference = norm_tokens(ref_text)
    hypothesis, owner = [], []
    # Split each recognised word into scoring tokens, and remember which word each token came from.
    for word_index, word in enumerate(hyp_words):
        # Add each scoring token of this word.
        for token in norm_tokens(word):
            hypothesis.append(token)
            owner.append(word_index)
    reference_count, hypothesis_count = len(reference), len(hypothesis)
    distance = np.zeros((reference_count + 1, hypothesis_count + 1), dtype=int)
    distance[:, 0] = np.arange(reference_count + 1)
    distance[0, :] = np.arange(hypothesis_count + 1)
    # Fill the edit-distance table, one reference token and one hypothesis token at a time.
    for reference_index in range(1, reference_count + 1):
        # Score this reference token against each hypothesis token.
        for hypothesis_index in range(1, hypothesis_count + 1):
            distance[reference_index, hypothesis_index] = min(
                distance[reference_index - 1, hypothesis_index] + 1,
                distance[reference_index, hypothesis_index - 1] + 1,
                distance[reference_index - 1, hypothesis_index - 1]
                + (reference[reference_index - 1] != hypothesis[hypothesis_index - 1]))
    token_correct = [False] * hypothesis_count
    reference_index, hypothesis_index = reference_count, hypothesis_count
    # Walk the table back from the end, marking each hypothesis token that matched.
    while reference_index > 0 and hypothesis_index > 0:
        matched_cost = (reference[reference_index - 1] != hypothesis[hypothesis_index - 1])
        # A diagonal step is a match or a substitution.
        if distance[reference_index, hypothesis_index] == distance[reference_index - 1, hypothesis_index - 1] + matched_cost:
            token_correct[hypothesis_index - 1] = reference[reference_index - 1] == hypothesis[hypothesis_index - 1]
            reference_index, hypothesis_index = reference_index - 1, hypothesis_index - 1
        elif distance[reference_index, hypothesis_index] == distance[reference_index, hypothesis_index - 1] + 1:
            # A left step is an extra hypothesis token.
            hypothesis_index -= 1
        else:
            # An up step is a missed reference token.
            reference_index -= 1
    word_correct = [True] * len(hyp_words)
    has_token = [False] * len(hyp_words)
    # A recognised word is right only when every one of its tokens matched.
    for token_index, word_index in enumerate(owner):
        has_token[word_index] = True
        word_correct[word_index] = word_correct[word_index] and token_correct[token_index]
    # A hyp "word" that is pure punctuation has no tokens: drop it from scoring by marking None later.
    return [word_correct[index] if has_token[index] else None for index in range(len(hyp_words))], int(distance[reference_count, hypothesis_count]), reference_count


def ece(probabilities: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Return the expected calibration error of the stated probabilities."""
    # No words means the error cannot be measured.
    if len(probabilities) == 0:
        return float("nan")
    band = np.minimum((probabilities * bins).astype(int), bins - 1)
    total = 0.0
    # Each confidence band adds its word count times the gap between stated and actual accuracy.
    for band_index in range(bins):
        in_band = band == band_index
        if in_band.any():
            total += in_band.sum() * abs(probabilities[in_band].mean() - correct[in_band].mean())
    return total / len(probabilities)


def fit_platt(probabilities: np.ndarray, correct: np.ndarray, iterations: int = 100, l2: float = 1e-3) -> tuple[float, float]:
    """Return the Platt slope and intercept that map the probabilities toward the observed correctness."""
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))
    weights = np.array([1.0, 0.0])  # start at identity
    features = np.stack([logits, np.ones_like(logits)], axis=1)
    # Newton steps stop when the weights barely move, or after the iteration limit.
    for iteration in range(iterations):
        predicted = 1 / (1 + np.exp(-(features @ weights)))
        gradient = features.T @ (predicted - correct) + l2 * weights
        hessian = (features * (predicted * (1 - predicted))[:, None]).T @ features + l2 * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.abs(step).max() < 1e-8:
            break
    return float(weights[0]), float(weights[1])


def reliability_rows(probabilities: np.ndarray, correct: np.ndarray, bins: int = 10) -> list[str]:
    """Return one report line for each confidence band that has words."""
    rows = []
    band = np.minimum((probabilities * bins).astype(int), bins - 1)
    # Each band reports how many words it holds, the stated confidence, and how often those words were right.
    for band_index in range(bins):
        in_band = band == band_index
        if in_band.any():
            rows.append(f"  {band_index * 100 // bins:3d}-{(band_index + 1) * 100 // bins:3d}%  {in_band.sum():5d} words  "
                        f"stated {probabilities[in_band].mean():6.1%}  actually right {correct[in_band].mean():6.1%}")
    return rows


def collect(data: Path, model_name: str, language: str | None, cache: Path) -> list[dict]:
    """Recognise every labelled clip. Results are cached per clip (keyed by model, clip
    path and reference text), so adding clips or fixing a transcript only re-runs those clips."""
    clips = sorted(path for path in data.rglob("*") if path.suffix.lower() in MEDIA and path.with_suffix(".txt").exists())
    silent = [clip for clip in clips if not has_audio_stream(clip)]
    # Clips with no sound are left for the lip-reading check.
    if silent:
        print(f"skipping {len(silent)} clips with no audio track (for the lip-reading phase)", file=sys.stderr)
        clips = [clip for clip in clips if clip not in silent]
    # A folder with no labelled sound cannot be scored.
    if not clips:
        sys.exit(f"no media files with matching .txt references under {data}")

    cached = {}
    # Reload earlier results so an unchanged clip is not recognised again.
    if cache.exists():
        # Reload each cached clip.
        for line in cache.read_text().splitlines():
            record = json.loads(line)
            cached[(record.get("model"), record.get("path"), record.get("ref"))] = record

    model = None
    records = []
    # Recognise each labelled clip, or reuse the cached result.
    for clip_number, clip in enumerate(clips, 1):
        reference = clip.with_suffix(".txt").read_text()
        relative = str(clip.relative_to(data))
        key = (model_name, relative, reference)
        # A cached clip with the same model and reference is reused.
        if key in cached:
            records.append(cached[key])
            continue
        model = model or load_model(model_name)
        segments, _ = transcribe_words(model, clip, language)
        words = [word for segment in segments for word in segment["words"]]
        flags, errors, reference_words = align_correct([word["word"] for word in words], reference)
        condition = str(clip.parent.relative_to(data)) if clip.parent != data else "."
        records.append({"model": model_name, "path": relative, "ref": reference, "clip": clip.stem, "condition": condition,
                        "errors": errors, "ref_words": reference_words,
                        "words": [{"word": word["word"], "p": word["probability"], "correct": flag}
                                  for word, flag in zip(words, flags) if flag is not None]})
        print(f"[{clip_number}/{len(clips)}] {condition}/{clip.stem}: {errors}/{reference_words} errors", file=sys.stderr)
    new_count = sum(1 for record in records if (record["model"], record["path"], record["ref"]) not in cached)
    print(f"{len(records) - new_count} clips from cache, {new_count} newly recognised", file=sys.stderr)
    cache.write_text("".join(json.dumps(record) + "\n" for record in records))
    return records


def main() -> None:
    """Fit a calibration on half the clips and report the held-out half."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, help="folder of media files with sibling .txt references")
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="en")
    parser.add_argument("--out", type=Path, default=Path("calibration.json"))
    parser.add_argument("--report", type=Path, default=None, help="also write the report to this file")
    args = parser.parse_args()

    records = collect(args.data, args.model, args.language, args.data / f".eval_cache_{args.model}.jsonl")

    def is_fit(clip: str) -> bool:
        """True when this clip name belongs to the half used for fitting."""
        return zlib.crc32(clip.encode()) % 2 == 0

    def arrays(group):
        """Return the confidences and the correct flags of every scored word in the group."""
        probabilities = np.array([word["p"] for record in group for word in record["words"]], dtype=float)
        correct = np.array([word["correct"] for record in group for word in record["words"]], dtype=float)
        return probabilities, correct

    fit_probabilities, fit_correct = arrays([record for record in records if is_fit(record["clip"])])
    slope, intercept = fit_platt(fit_probabilities, fit_correct)
    calibration = {"model": args.model, "method": "platt_logit", "a": slope, "b": intercept,
                   "fitted_on": str(args.data), "fit_words": int(len(fit_probabilities))}
    args.out.write_text(json.dumps(calibration, indent=2) + "\n")

    lines = [f"model: {args.model}   data: {args.data}",
             f"calibration fitted on {len(fit_probabilities)} words: a={slope:.3f} b={intercept:.3f}  -> {args.out}", ""]
    by_condition = defaultdict(list)
    # Group the clips by the folder they came from.
    for record in records:
        by_condition[record["condition"]].append(record)
    by_condition["ALL"] = records

    lines.append("Held-out half (not used for fitting):")
    lines.append(f"  {'condition':<16}{'WER':>7}{'words':>7}{'right':>8}{'stated':>8}{'ECE raw':>9}{'ECE cal':>9}")
    # Report each condition, with ALL last.
    for condition in sorted(by_condition, key=lambda name: (name == "ALL", name)):
        held_out = [record for record in by_condition[condition] if not is_fit(record["clip"])]
        probabilities, correct = arrays(held_out)
        # A condition with no held-out words is left out of the table.
        if len(probabilities) == 0:
            continue
        word_error = sum(record["errors"] for record in held_out) / max(1, sum(record["ref_words"] for record in held_out))
        calibrated = np.array([apply_calibration(value, calibration) for value in probabilities])
        lines.append(f"  {condition:<16}{word_error:7.1%}{len(probabilities):7d}{correct.mean():8.1%}{probabilities.mean():8.1%}"
                     f"{ece(probabilities, correct):9.3f}{ece(calibrated, correct):9.3f}")

    probabilities, correct = arrays([record for record in records if not is_fit(record["clip"])])
    calibrated = np.array([apply_calibration(value, calibration) for value in probabilities])
    lines += ["", "Reliability, held-out, raw confidence:"] + reliability_rows(probabilities, correct)
    lines += ["", "Reliability, held-out, calibrated confidence:"] + reliability_rows(calibrated, correct)

    report = "\n".join(lines)
    print(report)
    # Write the same report when a path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
