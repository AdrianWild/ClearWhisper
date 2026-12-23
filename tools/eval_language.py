#!/usr/bin/env python3
"""Score a language pack on FLEURS test clips.

Each language keeps its clips and transcripts in data/raw/fleurs_<code>/.
French stays in data/raw/fleurs_fr/. The script picks one recording of each of
40 sentences that every language in this check has, transcribes each clip with
Whisper small and that language set, and writes a report.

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
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    kept = []
    for ch in text:
        # Combining marks are part of the letter in Hindi and Arabic.
        # Python's \w drops them, which would split जाँच into separate pieces.
        if ch.isalnum() or ch in "' " or unicodedata.category(ch).startswith("M"):
            kept.append(ch)
        else:
            kept.append(" ")
    text = "".join(kept)
    # Whisper can put a space beside an apostrophe. Treat that as the same word.
    text = re.sub(r"\s*'\s*", "'", text)
    return [t.strip("'") for t in text.split() if t.strip("'")]


def char_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    return [ch for ch in text if ch.isalnum()]


def tokens_for(language: str, text: str) -> list[str]:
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


def edit_distance(hyp: list[str], ref: list[str]) -> tuple[int, int]:
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    return d[n][m], n


def score(language: str, hyp_words: list[str], ref: str) -> tuple[int, int]:
    ref_toks = tokens_for(language, ref)
    hyp_toks = []
    for word in hyp_words:
        hyp_toks.extend(tokens_for(language, word))
    return edit_distance(hyp_toks, ref_toks)


def _rows(language: str) -> list[tuple[str, str, str]]:
    spec = LANGUAGES[language]
    # French was downloaded under fleurs_fr, not fleurs_fr_fr.
    folder = "fleurs_fr" if language == "fr" else f"fleurs_{spec['fleurs']}"
    tsv = ROOT / "data" / "raw" / folder / "test.tsv"
    if not tsv.exists():
        raise SystemExit(f"error: missing {tsv}")
    rows = []
    seen = set()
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
    for language in LANGUAGES:
        present.append({row[0] for row in _rows(language)})
    shared = set.intersection(*present)
    chosen = [row[0] for row in _rows("fr") if row[0] in shared]
    if len(chosen) < limit:
        raise SystemExit(f"error: only {len(chosen)} sentences are in every language")
    return chosen[:limit]


def clips(language: str, sentence_ids: list[str]) -> list[tuple[Path, str]]:
    spec = LANGUAGES[language]
    folder = "fleurs_fr" if language == "fr" else f"fleurs_{spec['fleurs']}"
    audio = ROOT / "data" / "raw" / folder / "audio"
    by_id = {sentence_id: (filename, transcript) for sentence_id, filename, transcript in _rows(language)}
    chosen = []
    for sentence_id in sentence_ids:
        filename, transcript = by_id[sentence_id]
        wav = next(audio.rglob(filename), None)
        if wav is None:
            raise SystemExit(f"error: missing {spec['name']} audio {filename}")
        chosen.append((wav, transcript))
    return chosen


def report_path(language: str) -> Path:
    name = LANGUAGES[language]["name"].lower()
    # The first French check used that language's own first 40 sentences.
    # This check uses the sentences shared by every language, so it gets its own file.
    if language == "fr":
        return ROOT / "docs" / "checks" / "french_shared_pack_check.txt"
    return ROOT / "docs" / "checks" / f"{name}_pack_check.txt"


def run_language(model, language: str, sentence_ids: list[str]) -> dict:
    spec = LANGUAGES[language]
    picked = clips(language, sentence_ids)
    errors = 0
    units = 0
    lines = []
    for i, (wav, ref) in enumerate(picked, 1):
        audio = load_audio(wav)
        segs, info = transcribe(model, audio, language)
        hyp = [w["word"] for s in segs for w in s["words"]]
        err, n = score(language, hyp, ref)
        errors += err
        units += n
        rate = errors / max(1, units)
        print(
            f"{spec['name']} [{i}/{len(picked)}] {wav.name} {err}/{n}  running {rate:.1%}  lang {info.language}",
            file=sys.stderr,
        )
        lines.append(f"{wav.name}\t{err}\t{n}\t{info.language}")

    unit = spec["unit"]
    label = "Characters wrong" if unit == "characters" else "Words wrong"
    report = [
        f"{spec['name']} language pack check.",
        f"Speech: FLEURS {spec['name']} test ({spec['fleurs']}), one recording of each of {len(picked)} sentences.",
        "The sentences are the same IDs in every language in this check.",
        f"Model: Whisper small, language set to {spec['name']}. Lip reading off.",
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
    path = ROOT / "docs" / "checks" / "language_pack_check.txt"
    lines = [
        "Language pack check.",
        "Speech: FLEURS test, one recording of each of 40 sentences that every language in this check has.",
        "Model: Whisper small, language set to the clip language. Lip reading off.",
        "English, French, Arabic, Russian, Spanish, and Hindi are words wrong.",
        "Chinese is characters wrong, because the writing has no spaces between words.",
        "Chinese characters are compared after Traditional writing is converted to Simplified.",
        "The first French check used French's own first 40 sentences. See docs/checks/french_pack_check.txt.",
        "Confidence is not scored. The English confidence file was fitted on English clips.",
        "Lower is better.",
        "",
        "language\tunit\tclips\terrors\tunits\twrong",
    ]
    for row in rows:
        lines.append(
            f"{row['name']}\t{row['unit']}\t{row['clips']}\t{row['errors']}\t{row['units']}\t{row['rate']:.1%}"
        )
    lines.append("")
    path.write_text("\n".join(lines))
    print(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", choices=sorted(LANGUAGES), help="one language code, e.g. es")
    parser.add_argument("--all", action="store_true", help="score every language in this check")
    parser.add_argument("--clips", type=int, default=N_CLIPS)
    args = parser.parse_args()
    if bool(args.language) == bool(args.all):
        raise SystemExit("error: pass --language or --all")

    languages = list(LANGUAGES) if args.all else [args.language]
    sentence_ids = shared_sentence_ids(args.clips)
    model = load_model("small")
    rows = [run_language(model, language, sentence_ids) for language in languages]
    if args.all:
        write_summary(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
