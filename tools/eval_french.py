#!/usr/bin/env python3
"""Score French on FLEURS test clips.

The clips and transcripts stay in data/raw/fleurs_fr/. This script picks one
recording of each of the first 40 sentences, transcribes each clip with
Whisper small and language French, and writes words wrong to
docs/checks/french_pack_check.txt.

French scoring keeps accented letters. The English scorer drops them.

    .venv/bin/python tools/eval_french.py
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cwlib.asr import load_audio, load_model, transcribe  # noqa: E402

TSV = ROOT / "data" / "raw" / "fleurs_fr" / "test.tsv"
AUDIO = ROOT / "data" / "raw" / "fleurs_fr" / "audio"
REPORT = ROOT / "docs" / "checks" / "french_pack_check.txt"
N_CLIPS = 40


def french_tokens(text: str) -> list[str]:
    """Return the French words used for scoring, with accents kept and apostrophes joined."""
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    text = re.sub(r"[^\w' ]+", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    # Whisper writes "l 'un"; the reference writes "l'un". Treat those as the same word.
    text = re.sub(r"\s*'\s*", "'", text)
    return [token.strip("'") for token in text.split() if token.strip("'")]


def words_wrong(hypothesis: list[str], reference: str) -> tuple[int, int]:
    """Return the edit distance and the reference word count."""
    reference_tokens = french_tokens(reference)
    hypothesis_tokens = []
    # Each recognised word is split into the same scoring tokens as the reference.
    for word in hypothesis:
        hypothesis_tokens.extend(french_tokens(word))
    reference_count, hypothesis_count = len(reference_tokens), len(hypothesis_tokens)
    distance = [[0] * (hypothesis_count + 1) for _ in range(reference_count + 1)]
    # The first column is the cost of deleting every reference token so far.
    for reference_index in range(reference_count + 1):
        distance[reference_index][0] = reference_index
    # The first row is the cost of inserting every hypothesis token so far.
    for hypothesis_index in range(hypothesis_count + 1):
        distance[0][hypothesis_index] = hypothesis_index
    # Fill the edit-distance table.
    for reference_index in range(1, reference_count + 1):
        # Score this reference token against each hypothesis token.
        for hypothesis_index in range(1, hypothesis_count + 1):
            distance[reference_index][hypothesis_index] = min(
                distance[reference_index - 1][hypothesis_index] + 1,
                distance[reference_index][hypothesis_index - 1] + 1,
                distance[reference_index - 1][hypothesis_index - 1]
                + (reference_tokens[reference_index - 1] != hypothesis_tokens[hypothesis_index - 1]),
            )
    return distance[reference_count][hypothesis_count], reference_count


def clips(limit: int) -> list[tuple[Path, str]]:
    """Return one recording and transcript for each of the first sentences, up to limit."""
    chosen = []
    seen = set()
    # Take the first unused sentence that has both a recording and a transcript.
    for line in TSV.read_text().splitlines():
        parts = line.split("\t")
        # A short row is not a FLEURS record.
        if len(parts) < 4:
            continue
        sentence_id, filename, transcript = parts[0], parts[1], parts[3]
        # A sentence already taken is skipped, so each sentence is scored once.
        if sentence_id in seen:
            continue
        wav = next(AUDIO.rglob(filename), None)
        # A missing recording or an empty transcript cannot be scored.
        if wav is None or not transcript.strip():
            continue
        seen.add(sentence_id)
        chosen.append((wav, transcript.strip()))
        if len(chosen) >= limit:
            break
    # Too few clips means the French set is incomplete.
    if len(chosen) < limit:
        raise SystemExit(f"error: found only {len(chosen)} French clips")
    return chosen


def main() -> int:
    """Transcribe the French clips and write the words-wrong report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--clips", type=int, default=N_CLIPS)
    args = parser.parse_args()

    picked = clips(args.clips)
    model = load_model("small")
    errors = 0
    words = 0
    lines = []
    # Score each chosen clip and keep a running words-wrong rate.
    for clip_number, (wav, reference) in enumerate(picked, 1):
        audio = load_audio(wav)
        segments, info = transcribe(model, audio, "fr")
        hypothesis = [word["word"] for segment in segments for word in segment["words"]]
        clip_errors, clip_words = words_wrong(hypothesis, reference)
        errors += clip_errors
        words += clip_words
        rate = errors / max(1, words)
        print(f"[{clip_number}/{len(picked)}] {wav.name} {clip_errors}/{clip_words}  running {rate:.1%}  lang {info.language}",
              file=sys.stderr)
        lines.append(f"{wav.name}\t{clip_errors}\t{clip_words}\t{info.language}")

    report = [
        "French language check.",
        f"Speech: FLEURS French test, one recording of each of {len(picked)} sentences.",
        "Model: Whisper small, language set to French. Lip reading off.",
        "Words wrong keeps accented letters. Lower is better.",
        "A space beside an apostrophe is not an error. A digit and a spoken number are different words.",
        "Word times are Whisper's own times. The English aligner is not used.",
        "Confidence is not scored here. The English confidence file was fitted on English clips.",
        "",
        f"Clips: {len(picked)}",
        f"Words wrong: {errors / max(1, words):.1%} ({errors} of {words})",
        "",
        "clip\terrors\twords\tlanguage",
        *lines,
        "",
    ]
    args.report.write_text("\n".join(report))
    print(args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
