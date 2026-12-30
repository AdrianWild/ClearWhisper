#!/usr/bin/env python3
"""Score the languages added after the seven-language FLEURS check.

Korean, Japanese, and Khalkha Mongolian use FLEURS test clips. Each of those
languages is scored on the first 40 sentence IDs in its own test file, one
recording each. Those IDs are not the shared set used for the first seven
languages, because Korean and Japanese do not contain every sentence in that
set.

Japanese is scored by character. Whisper writes Japanese with spaces between
short pieces, and the FLEURS reference uses spaces in different places.

Tibetan is scored by syllable, after the syllable mark ་ and spaces are both
treated as breaks. Lhasa uses the NICT-Tib1 test speakers. Amdo and Kham use
the MUC public speech-translation test. Balti uses the BaltiVoice validation
speakers. Buryat uses the Shinekhen-Buryat test clips, scored against the
phonetic spelling that model writes.

North Korean uses the Korean recognizer, and FLEURS has no North Korean split,
so North Korean is not scored here. A language is scored only when its clips
and transcripts are already under data/raw/.

    .venv/bin/python tools/eval_added_language.py --language ko
    .venv/bin/python tools/eval_added_language.py --fleurs
    .venv/bin/python tools/eval_added_language.py --language bo
    .venv/bin/python tools/eval_added_language.py --local
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cwlib.asr import load_audio, load_model, transcribe  # noqa: E402
from cwlib.languages import get, uses_shipped_whisper  # noqa: E402
from tools.eval_language import char_tokens, edit_distance, word_tokens  # noqa: E402

N_CLIPS = 40

# FLEURS folder, display name, and scoring unit.
FLEURS = {
    "ko": {"fleurs": "ko_kr", "name": "South Korean", "unit": "words"},
    "ja": {"fleurs": "ja_jp", "name": "Japanese", "unit": "characters"},
    "mn": {"fleurs": "mn_mn", "name": "Mongolian, Khalkha", "unit": "words"},
}

# Local clip folder under data/raw/added_scores/, display name, scoring unit, and source line.
LOCAL = {
    "bo": {
        "folder": "lhasa",
        "name": "Tibetan, Lhasa",
        "unit": "syllables",
        "source": "NICT-Tib1 test, the first 40 clips. The three test speakers are not in the training speakers.",
    },
    "adx": {
        "folder": "muc-amdo",
        "name": "Tibetan, Amdo",
        "unit": "syllables",
        "source": "MUC public speech-translation test, Amdo, the first 40 clips.",
    },
    "khg": {
        "folder": "muc-kham",
        "name": "Tibetan, Kham",
        "unit": "syllables",
        "source": "MUC public speech-translation test, Kham, the first 40 clips.",
    },
    "bft": {
        "folder": "balti",
        "name": "Balti",
        "unit": "words",
        "source": "BaltiVoice validation, the first 40 clips. Those speakers are not in the training speakers.",
    },
    "bxr": {
        "folder": "buryat",
        "name": "Buryat",
        "unit": "words",
        "source": "Shinekhen-Buryat test, the first 40 clips, scored against the phonetic spelling.",
    },
}

REPORT_SLUG = {
    "ko": "korean",
    "ja": "japanese",
    "mn": "khalkha",
    "bo": "lhasa",
    "adx": "amdo",
    "khg": "kham",
    "bft": "balti",
    "bxr": "buryat",
}


def tokens_for(unit: str, text: str) -> list[str]:
    """Split the text into the units this language is scored on."""
    if unit == "characters":
        return char_tokens(text)
    if unit == "syllables":
        text = text.replace("་", " ").replace("|", " ")
        return word_tokens(text)
    return word_tokens(text)


def score(unit: str, hypothesis: str, reference: str) -> tuple[int, int]:
    """Return the edit distance and the reference length."""
    return edit_distance(tokens_for(unit, hypothesis), tokens_for(unit, reference))


def fleurs_rows(folder: str) -> list[tuple[str, str, str]]:
    """Return the first recording of each FLEURS sentence, with its transcript."""
    table = ROOT / "data" / "raw" / f"fleurs_{folder}" / "test.tsv"
    if not table.exists():
        raise SystemExit(f"error: missing {table}")
    rows = []
    seen = set()
    # Keep the first recording of each sentence that has a transcript.
    for line in table.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 4 or parts[0] in seen or not parts[3].strip():
            continue
        seen.add(parts[0])
        rows.append((parts[0], parts[1], parts[3].strip()))
    return rows


def fleurs_clips(language: str, limit: int) -> list[tuple[Path, str]]:
    """Return the first FLEURS clips for this language, up to the limit."""
    spec = FLEURS[language]
    audio = ROOT / "data" / "raw" / f"fleurs_{spec['fleurs']}" / "audio"
    chosen = []
    # Take the first sentence IDs, and stop when a recording is missing.
    for _sentence_id, filename, transcript in fleurs_rows(spec["fleurs"])[:limit]:
        wav = next(audio.rglob(filename), None)
        if wav is None:
            raise SystemExit(f"error: missing {spec['name']} audio {filename}")
        chosen.append((wav, transcript))
    return chosen


def local_clips(language: str, limit: int) -> list[tuple[Path, str]]:
    """Return the first local clips for this language, up to the limit."""
    spec = LOCAL[language]
    folder = ROOT / "data" / "raw" / "added_scores" / spec["folder"]
    manifest = folder / "manifest.tsv"
    if not manifest.exists():
        raise SystemExit(f"error: missing {manifest}")
    chosen = []
    # Keep each clip that has a transcript, until the limit is reached.
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        filename, transcript = line.split("\t", 1)
        wav = folder / filename
        if not wav.exists():
            raise SystemExit(f"error: missing {spec['name']} audio {wav}")
        if transcript.strip():
            chosen.append((wav, transcript.strip()))
        if len(chosen) == limit:
            break
    if len(chosen) < limit:
        raise SystemExit(f"error: {spec['name']} has {len(chosen)} clips, need {limit}")
    return chosen


def report_path(language: str) -> Path:
    """Return the check file for this language."""
    return ROOT / "docs" / "checks" / f"{REPORT_SLUG[language]}_pack_check.txt"


class Reader:
    """The same recognizer the program uses for this language."""

    def __init__(self):
        """Start with no model loaded."""
        self._whisper = None
        self._specialist = None

    def text(self, language: str, wav: Path) -> tuple[str, str]:
        """Return the transcript and the language the recognizer used."""
        audio = load_audio(wav)
        # Korean and Japanese stay on the shipped Whisper model.
        if uses_shipped_whisper(language):
            if self._whisper is None:
                self._whisper = load_model("small")
            segments, info = transcribe(self._whisper, audio, language)
        else:
            if self._specialist is None:
                from cwlib.specialist import Specialist
                self._specialist = Specialist()
            segments, info = self._specialist.transcribe(get(language), audio)
        # Score the transcript. Tibetan is written without spaces, and the
        # word list can be empty even when the sentence text is present.
        return " ".join(segment["text"] for segment in segments if segment["text"]), info.language


def run_clips(reader: Reader, language: str, name: str, unit: str, clips: list[tuple[Path, str]], source: str, model_note: str) -> dict:
    """Score each clip, write the check file, and return the totals."""
    errors = 0
    units = 0
    lines = []
    # Score each clip and keep a running error rate.
    for clip_number, (wav, reference) in enumerate(clips, 1):
        hypothesis, detected = reader.text(language, wav)
        clip_errors, clip_units = score(unit, hypothesis, reference)
        errors += clip_errors
        units += clip_units
        rate = errors / max(1, units)
        print(
            f"{name} [{clip_number}/{len(clips)}] {wav.name} {clip_errors}/{clip_units}  running {rate:.1%}  lang {detected}",
            file=sys.stderr,
        )
        lines.append(f"{wav.name}\t{clip_errors}\t{clip_units}\t{detected}")

    label = {
        "characters": "Characters wrong",
        "syllables": "Syllables wrong",
    }.get(unit, "Words wrong")
    if unit == "characters":
        unit_note = "Characters wrong ignores spaces and punctuation. Lower is better."
    elif unit == "syllables":
        unit_note = "Syllables wrong splits on the mark ་ and on spaces. Lower is better."
    else:
        unit_note = f"{label} keeps the letters of that language. Lower is better."
    report = [
        f"{name} language pack check.",
        f"Speech: {source}",
        f"Model: {model_note} Lip reading off.",
        unit_note,
        "A space beside an apostrophe is not an error. A digit and a spoken number are different words.",
        "Confidence is not scored here. The English confidence file was fitted on English clips.",
        "",
        f"Clips: {len(clips)}",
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
        "name": name,
        "unit": unit,
        "clips": len(clips),
        "errors": errors,
        "units": units,
        "rate": errors / max(1, units),
        "report": path,
    }


def model_note(language: str, name: str) -> str:
    """Return the model line written at the top of the check file."""
    if uses_shipped_whisper(language):
        return f"Whisper small, language set to {name}."
    return (
        f"the {name} model ClearWhisper uses for that language. "
        "Temperature 0, unless the transcript repeats and the usual fallback reads the clip again."
    )


def run_fleurs(reader: Reader, language: str, limit: int) -> dict:
    """Score one FLEURS language and write its check file."""
    spec = FLEURS[language]
    clips = fleurs_clips(language, limit)
    source = (
        f"FLEURS {spec['name']} test ({spec['fleurs']}), one recording of each of the first {len(clips)} sentence IDs."
    )
    return run_clips(reader, language, spec["name"], spec["unit"], clips, source, model_note(language, spec["name"]))


def run_local(reader: Reader, language: str, limit: int) -> dict:
    """Score one language that has local clips and write its check file."""
    spec = LOCAL[language]
    clips = local_clips(language, limit)
    return run_clips(
        reader, language, spec["name"], spec["unit"], clips, spec["source"], model_note(language, spec["name"]),
    )


def main() -> int:
    """Score the languages named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", choices=sorted([*FLEURS, *LOCAL]), help="one language code, e.g. ko or bo")
    parser.add_argument("--fleurs", action="store_true", help="score Korean, Japanese, and Khalkha Mongolian")
    parser.add_argument("--local", action="store_true", help="score the added languages that have local clips")
    parser.add_argument("--clips", type=int, default=N_CLIPS)
    args = parser.parse_args()
    chosen = sum(bool(flag) for flag in (args.language, args.fleurs, args.local))
    if chosen != 1:
        raise SystemExit("error: pass --language, --fleurs, or --local")

    reader = Reader()
    if args.fleurs:
        # Score each FLEURS language in turn.
        for language in FLEURS:
            run_fleurs(reader, language, args.clips)
    elif args.local:
        # Score each local language in turn.
        for language in LOCAL:
            run_local(reader, language, args.clips)
    elif args.language in FLEURS:
        run_fleurs(reader, args.language, args.clips)
    else:
        run_local(reader, args.language, args.clips)
    return 0


if __name__ == "__main__":
    sys.exit(main())
