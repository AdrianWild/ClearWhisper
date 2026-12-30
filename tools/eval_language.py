#!/usr/bin/env python3
"""Score a language on FLEURS test clips.

Each language keeps its clips and transcripts in data/raw/fleurs_<code>/.
French stays in data/raw/fleurs_fr/. The script picks one recording of each of
40 sentences that every language in this check has, transcribes each clip with
the model ClearWhisper uses for that language, and writes a report.

Word languages keep their own letters. Chinese is scored by character, because
the writing has no spaces between words. The English scorer is not used: it
drops non-ASCII letters.

    .venv/bin/python tools/eval_language.py --language es
    .venv/bin/python tools/eval_language.py --all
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
from cwlib.languages import get, uses_shipped_whisper, whisper_size_for  # noqa: E402

N_CLIPS = 40

# FLEURS folder, Whisper language code, report name, and how to score.
LANGUAGES = {
    "en": {"fleurs": "en_us", "name": "English", "unit": "words"},
    "fr": {"fleurs": "fr_fr", "name": "French", "unit": "words"},
    "ar": {"fleurs": "ar_eg", "name": "Arabic", "unit": "words"},
    "zh": {"fleurs": "cmn_hans_cn", "name": "Chinese", "unit": "characters"},
    "ru": {"fleurs": "ru_ru", "name": "Russian", "unit": "words"},
    "es": {"fleurs": "es_419", "name": "Spanish", "unit": "words"},
    "hi": {"fleurs": "hi_in", "name": "Hindi", "unit": "words"},
}


def word_tokens(text: str) -> list[str]:
    """Return the words used for scoring, with the letters of the language kept."""
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    kept = []
    # Keep letters, digits, apostrophes, and combining marks. Everything else becomes a space.
    for character in text:
        # Combining marks are part of the letter in Hindi and Arabic.
        # Python's \w drops them, which would split जाँच into separate pieces.
        if character.isalnum() or character in "' " or unicodedata.category(character).startswith("M"):
            kept.append(character)
        else:
            kept.append(" ")
    text = "".join(kept)
    # Whisper can put a space beside an apostrophe. Treat that as the same word.
    text = re.sub(r"\s*'\s*", "'", text)
    return [token.strip("'") for token in text.split() if token.strip("'")]


def char_tokens(text: str) -> list[str]:
    """Return the letters and digits used when a language is scored by character."""
    text = unicodedata.normalize("NFC", text).lower()
    return [character for character in text if character.isalnum()]


def tokens_for(language: str, text: str) -> list[str]:
    """Return the scoring tokens for this language."""
    # Chinese is scored by character, after Traditional writing is converted to Simplified.
    if LANGUAGES[language]["unit"] == "characters":
        # FLEURS Chinese is Simplified. Whisper small often writes Traditional.
        # Score the characters after both sides are Simplified.
        try:
            from opencc import OpenCC
        except ImportError as exc:
            raise SystemExit("error: Chinese scoring needs opencc-python-reimplemented") from exc
        text = OpenCC("t2s").convert(text)
        return char_tokens(text)
    return word_tokens(text)


def edit_distance(hypothesis: list[str], reference: list[str]) -> tuple[int, int]:
    """Return the edit distance and the reference token count."""
    reference_count, hypothesis_count = len(reference), len(hypothesis)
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
                + (reference[reference_index - 1] != hypothesis[hypothesis_index - 1]),
            )
    return distance[reference_count][hypothesis_count], reference_count


def score(language: str, hypothesis_words: list[str], reference: str) -> tuple[int, int]:
    """Return the edit distance and the reference unit count for one clip."""
    reference_tokens = tokens_for(language, reference)
    hypothesis_tokens = []
    # Each recognised word is split into the same scoring tokens as the reference.
    for word in hypothesis_words:
        hypothesis_tokens.extend(tokens_for(language, word))
    return edit_distance(hypothesis_tokens, reference_tokens)


def language_rows(language: str) -> list[tuple[str, str, str]]:
    """Return the first recording of each sentence in this language's FLEURS test file."""
    spec = LANGUAGES[language]
    # French was downloaded under fleurs_fr, not fleurs_fr_fr.
    folder = "fleurs_fr" if language == "fr" else f"fleurs_{spec['fleurs']}"
    tsv = ROOT / "data" / "raw" / folder / "test.tsv"
    # A missing test file means this language was not downloaded.
    if not tsv.exists():
        raise SystemExit(f"error: missing {tsv}")
    rows = []
    seen = set()
    # Keep the first row of each sentence that has a transcript.
    for line in tsv.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 4 or parts[0] in seen or not parts[3].strip():
            continue
        seen.add(parts[0])
        rows.append((parts[0], parts[1], parts[3].strip()))
    return rows


def shared_sentence_ids(limit: int) -> list[str]:
    """First sentence IDs, in French test order, that every language in this check has."""
    present = []
    # Collect the sentence ids each language has.
    for language in LANGUAGES:
        present.append({row[0] for row in language_rows(language)})
    shared = set.intersection(*present)
    chosen = [row[0] for row in language_rows("fr") if row[0] in shared]
    # Too few shared sentences means one language's set is incomplete.
    if len(chosen) < limit:
        raise SystemExit(f"error: only {len(chosen)} sentences are in every language")
    return chosen[:limit]


def clips(language: str, sentence_ids: list[str]) -> list[tuple[Path, str]]:
    """Return the recording and transcript for each requested sentence."""
    spec = LANGUAGES[language]
    folder = "fleurs_fr" if language == "fr" else f"fleurs_{spec['fleurs']}"
    audio = ROOT / "data" / "raw" / folder / "audio"
    by_id = {sentence_id: (filename, transcript) for sentence_id, filename, transcript in language_rows(language)}
    chosen = []
    # Find the recording for each shared sentence.
    for sentence_id in sentence_ids:
        filename, transcript = by_id[sentence_id]
        wav = next(audio.rglob(filename), None)
        # A missing recording stops the check.
        if wav is None:
            raise SystemExit(f"error: missing {spec['name']} audio {filename}")
        chosen.append((wav, transcript))
    return chosen


def report_path(language: str) -> Path:
    """Return the report file for this language."""
    name = LANGUAGES[language]["name"].lower()
    # The first French check used that language's own first 40 sentences.
    # This check uses the sentences shared by every language, so it gets its own file.
    if language == "fr":
        return ROOT / "docs" / "checks" / "french_shared_pack_check.txt"
    return ROOT / "docs" / "checks" / f"{name}_pack_check.txt"


def model_line(language: str) -> str:
    """Return the model sentence written at the top of the language report."""
    spec = LANGUAGES[language]
    # Hindi uses its own Whisper model. Arabic uses turbo when the size is left at small.
    if not uses_shipped_whisper(language):
        return f"Model: the {spec['name']} model ClearWhisper uses for that language. Lip reading off."
    size = whisper_size_for(language)
    return f"Model: Whisper {size}, language set to {spec['name']}. Lip reading off."


def run_language(models: dict, language: str, sentence_ids: list[str]) -> dict:
    """Transcribe the shared sentences in one language and write that language's report."""
    spec = LANGUAGES[language]
    picked = clips(language, sentence_ids)
    errors = 0
    units = 0
    lines = []
    # Score each chosen clip and keep a running error rate.
    for clip_number, (wav, reference) in enumerate(picked, 1):
        audio = load_audio(wav)
        # Hindi is read by its own model. The other languages in this check use Whisper.
        if uses_shipped_whisper(language):
            size = whisper_size_for(language)
            if size not in models:
                models[size] = load_model(size)
            segments, info = transcribe(models[size], audio, language)
        else:
            if "specialist" not in models:
                from cwlib.specialist import Specialist
                models["specialist"] = Specialist()
            segments, info = models["specialist"].transcribe(get(language), audio)
        hypothesis = [word["word"] for segment in segments for word in segment["words"]]
        clip_errors, clip_units = score(language, hypothesis, reference)
        errors += clip_errors
        units += clip_units
        rate = errors / max(1, units)
        print(
            f"{spec['name']} [{clip_number}/{len(picked)}] {wav.name} {clip_errors}/{clip_units}  running {rate:.1%}  lang {info.language}",
            file=sys.stderr,
        )
        lines.append(f"{wav.name}\t{clip_errors}\t{clip_units}\t{info.language}")

    unit = spec["unit"]
    label = "Characters wrong" if unit == "characters" else "Words wrong"
    report = [
        f"{spec['name']} language check.",
        f"Speech: FLEURS {spec['name']} test ({spec['fleurs']}), one recording of each of {len(picked)} sentences.",
        "The sentences are the same IDs in every language in this check.",
        model_line(language),
        (
            "Characters wrong is scored after Traditional characters are converted to Simplified. Lower is better."
            if unit == "characters"
            else f"{label} keeps the letters of that language. Lower is better."
        ),
        "A space beside an apostrophe is not an error. A digit and a spoken number are different words.",
        "Word times are Whisper's own times. The English aligner is not used.",
        "Confidence is not scored here. The English confidence file was fitted on English clips.",
        "",
        f"Clips: {len(picked)}",
        f"{label}: {errors / max(1, units):.1%} ({errors} of {units})",
        "",
        f"clip\terrors\t{unit}\tlanguage",
        *lines,
        "",
    ]
    path = report_path(language)
    path.write_text("\n".join(report))
    print(path)
    return {
        "language": language,
        "name": spec["name"],
        "unit": unit,
        "clips": len(picked),
        "errors": errors,
        "units": units,
        "rate": errors / max(1, units),
        "report": path,
    }


def write_summary(rows: list[dict]) -> Path:
    """Write the summary table for every language in this check."""
    path = ROOT / "docs" / "checks" / "language_pack_check.txt"
    lines = [
        "Language pack check.",
        "Speech: FLEURS test, one recording of each of 40 sentences that every language in this check has.",
        "Model: Whisper small, except Hindi uses the Vaani model and Arabic uses large-v3-turbo.",
        "English, French, Arabic, Russian, Spanish, and Hindi are words wrong.",
        "Chinese is characters wrong, because the writing has no spaces between words.",
        "Chinese characters are compared after Traditional writing is converted to Simplified.",
        "The first French check used French's own first 40 sentences. See docs/checks/french_pack_check.txt.",
        "Confidence is not scored. The English confidence file was fitted on English clips.",
        "Lower is better.",
        "",
        "language\tunit\tclips\terrors\tunits\twrong",
    ]
    # One summary row per language.
    for row in rows:
        lines.append(
            f"{row['name']}\t{row['unit']}\t{row['clips']}\t{row['errors']}\t{row['units']}\t{row['rate']:.1%}"
        )
    lines.append("")
    path.write_text("\n".join(lines))
    print(path)
    return path


def main() -> int:
    """Score one language, or every language in this check."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", choices=sorted(LANGUAGES), help="one language code, e.g. es")
    parser.add_argument("--all", action="store_true", help="score every language in this check")
    parser.add_argument("--clips", type=int, default=N_CLIPS)
    args = parser.parse_args()
    # Exactly one of --language and --all must be given.
    if bool(args.language) == bool(args.all):
        raise SystemExit("error: pass --language or --all")

    languages = list(LANGUAGES) if args.all else [args.language]
    sentence_ids = shared_sentence_ids(args.clips)
    models = {}
    rows = [run_language(models, language, sentence_ids) for language in languages]
    # The summary is written only when every language was scored.
    if args.all:
        write_summary(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
