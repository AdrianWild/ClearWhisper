#!/usr/bin/env python3
"""Score the country languages that are not yet in the language matrix.

Each language is scored on the first 40 sentence IDs in its own FLEURS test
file, one recording each. That is the same check used for Korean and Japanese.
The sentences are not the shared set from the first seven-language check.

Whisper small reads a language that model already has a setting for. The other
FLEURS languages in this list use one adapter of facebook/mms-1b-all.

Languages whose writing has no spaces between words are scored by character:
Khmer, Lao, Burmese, and Thai.

Sesotho is scored on FLEURS Northern Sotho, because FLEURS has no Sesotho split.
Pulaar is scored on FLEURS Fula, because FLEURS has no separate Pulaar split.

    .venv/bin/python tools/eval_country_language.py --fetch
    .venv/bin/python tools/eval_country_language.py --whisper
    .venv/bin/python tools/eval_country_language.py --mms
    .venv/bin/python tools/eval_country_language.py --language de
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cwlib.asr import load_audio, load_model, transcribe  # noqa: E402
from cwlib.languages import Language  # noqa: E402
from tools.eval_added_language import score  # noqa: E402

N_CLIPS = 40
FLEURS_BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"

# name, FLEURS folder, Whisper code or None, MMS adapter or None, scoring unit, report slug, clip note.
# Whisper code is set when Whisper small already has that language.
LANGUAGES = (
    {"name": "Catalan", "fleurs": "ca_es", "whisper": "ca", "mms": None, "unit": "words", "slug": "catalan", "note": ""},
    {"name": "German", "fleurs": "de_de", "whisper": "de", "mms": None, "unit": "words", "slug": "german", "note": ""},
    {"name": "Belarusian", "fleurs": "be_by", "whisper": "be", "mms": None, "unit": "words", "slug": "belarusian", "note": ""},
    {"name": "Dutch", "fleurs": "nl_nl", "whisper": "nl", "mms": None, "unit": "words", "slug": "dutch", "note": ""},
    {"name": "Bosnian", "fleurs": "bs_ba", "whisper": "bs", "mms": None, "unit": "words", "slug": "bosnian", "note": ""},
    {"name": "Bulgarian", "fleurs": "bg_bg", "whisper": "bg", "mms": None, "unit": "words", "slug": "bulgarian", "note": ""},
    {"name": "Croatian", "fleurs": "hr_hr", "whisper": "hr", "mms": None, "unit": "words", "slug": "croatian", "note": ""},
    {"name": "Greek", "fleurs": "el_gr", "whisper": "el", "mms": None, "unit": "words", "slug": "greek", "note": ""},
    {"name": "Czech", "fleurs": "cs_cz", "whisper": "cs", "mms": None, "unit": "words", "slug": "czech", "note": ""},
    {"name": "Danish", "fleurs": "da_dk", "whisper": "da", "mms": None, "unit": "words", "slug": "danish", "note": ""},
    {"name": "Estonian", "fleurs": "et_ee", "whisper": "et", "mms": None, "unit": "words", "slug": "estonian", "note": ""},
    {"name": "Finnish", "fleurs": "fi_fi", "whisper": "fi", "mms": None, "unit": "words", "slug": "finnish", "note": ""},
    {"name": "Hungarian", "fleurs": "hu_hu", "whisper": "hu", "mms": None, "unit": "words", "slug": "hungarian", "note": ""},
    {"name": "Icelandic", "fleurs": "is_is", "whisper": "is", "mms": None, "unit": "words", "slug": "icelandic", "note": ""},
    {"name": "Italian", "fleurs": "it_it", "whisper": "it", "mms": None, "unit": "words", "slug": "italian", "note": ""},
    {"name": "Latvian", "fleurs": "lv_lv", "whisper": "lv", "mms": None, "unit": "words", "slug": "latvian", "note": ""},
    {"name": "Lithuanian", "fleurs": "lt_lt", "whisper": "lt", "mms": None, "unit": "words", "slug": "lithuanian", "note": ""},
    {"name": "Luxembourgish", "fleurs": "lb_lu", "whisper": "lb", "mms": None, "unit": "words", "slug": "luxembourgish", "note": ""},
    {"name": "Maltese", "fleurs": "mt_mt", "whisper": "mt", "mms": None, "unit": "words", "slug": "maltese", "note": ""},
    {"name": "Romanian", "fleurs": "ro_ro", "whisper": "ro", "mms": None, "unit": "words", "slug": "romanian", "note": ""},
    {"name": "Macedonian", "fleurs": "mk_mk", "whisper": "mk", "mms": None, "unit": "words", "slug": "macedonian", "note": ""},
    {"name": "Norwegian", "fleurs": "nb_no", "whisper": "no", "mms": None, "unit": "words", "slug": "norwegian", "note": ""},
    {"name": "Polish", "fleurs": "pl_pl", "whisper": "pl", "mms": None, "unit": "words", "slug": "polish", "note": ""},
    {"name": "Portuguese", "fleurs": "pt_br", "whisper": "pt", "mms": None, "unit": "words", "slug": "portuguese", "note": ""},
    {"name": "Serbian", "fleurs": "sr_rs", "whisper": "sr", "mms": None, "unit": "words", "slug": "serbian", "note": ""},
    {"name": "Slovak", "fleurs": "sk_sk", "whisper": "sk", "mms": None, "unit": "words", "slug": "slovak", "note": ""},
    {"name": "Slovenian", "fleurs": "sl_si", "whisper": "sl", "mms": None, "unit": "words", "slug": "slovenian", "note": ""},
    {"name": "Swedish", "fleurs": "sv_se", "whisper": "sv", "mms": None, "unit": "words", "slug": "swedish", "note": ""},
    {"name": "Ukrainian", "fleurs": "uk_ua", "whisper": "uk", "mms": None, "unit": "words", "slug": "ukrainian", "note": ""},
    {"name": "Pashto", "fleurs": "ps_af", "whisper": "ps", "mms": None, "unit": "words", "slug": "pashto", "note": ""},
    {"name": "Armenian", "fleurs": "hy_am", "whisper": "hy", "mms": None, "unit": "words", "slug": "armenian", "note": ""},
    {"name": "Azerbaijani", "fleurs": "az_az", "whisper": "az", "mms": None, "unit": "words", "slug": "azerbaijani", "note": ""},
    {"name": "Malay", "fleurs": "ms_my", "whisper": "ms", "mms": None, "unit": "words", "slug": "malay", "note": ""},
    {"name": "Khmer", "fleurs": "km_kh", "whisper": "km", "mms": None, "unit": "characters", "slug": "khmer", "note": ""},
    {"name": "Georgian", "fleurs": "ka_ge", "whisper": "ka", "mms": None, "unit": "words", "slug": "georgian", "note": ""},
    {"name": "Javanese", "fleurs": "jv_id", "whisper": "jw", "mms": None, "unit": "words", "slug": "javanese", "note": ""},
    {"name": "Lao", "fleurs": "lo_la", "whisper": "lo", "mms": None, "unit": "characters", "slug": "lao", "note": ""},
    {"name": "Burmese", "fleurs": "my_mm", "whisper": "my", "mms": None, "unit": "characters", "slug": "burmese", "note": ""},
    {"name": "Tajik", "fleurs": "tg_tj", "whisper": "tg", "mms": None, "unit": "words", "slug": "tajik", "note": ""},
    {"name": "Thai", "fleurs": "th_th", "whisper": "th", "mms": None, "unit": "characters", "slug": "thai", "note": ""},
    {"name": "Turkish", "fleurs": "tr_tr", "whisper": "tr", "mms": None, "unit": "words", "slug": "turkish", "note": ""},
    {"name": "Uzbek", "fleurs": "uz_uz", "whisper": "uz", "mms": None, "unit": "words", "slug": "uzbek", "note": ""},
    {"name": "Vietnamese", "fleurs": "vi_vn", "whisper": "vi", "mms": None, "unit": "words", "slug": "vietnamese", "note": ""},
    {"name": "Amharic", "fleurs": "am_et", "whisper": "am", "mms": None, "unit": "words", "slug": "amharic", "note": ""},
    {"name": "Hausa", "fleurs": "ha_ng", "whisper": "ha", "mms": None, "unit": "words", "slug": "hausa", "note": ""},
    {"name": "Yoruba", "fleurs": "yo_ng", "whisper": "yo", "mms": None, "unit": "words", "slug": "yoruba", "note": ""},
    {"name": "Somali", "fleurs": "so_so", "whisper": "so", "mms": None, "unit": "words", "slug": "somali", "note": ""},
    {"name": "Shona", "fleurs": "sn_zw", "whisper": "sn", "mms": None, "unit": "words", "slug": "shona", "note": ""},
    {"name": "Kyrgyz", "fleurs": "ky_kg", "whisper": None, "mms": "kir", "unit": "words", "slug": "kyrgyz", "note": ""},
    {"name": "Cebuano", "fleurs": "ceb_ph", "whisper": None, "mms": "ceb", "unit": "words", "slug": "cebuano", "note": ""},
    {"name": "Umbundu", "fleurs": "umb_ao", "whisper": None, "mms": "umb", "unit": "words", "slug": "umbundu", "note": ""},
    {"name": "Kabuverdianu", "fleurs": "kea_cv", "whisper": None, "mms": "kea", "unit": "words", "slug": "kabuverdianu", "note": ""},
    {"name": "Pulaar", "fleurs": "ff_sn", "whisper": None, "mms": "ful", "unit": "words", "slug": "pulaar", "note": "FLEURS has Fula, not a separate Pulaar split."},
    {"name": "Sesotho", "fleurs": "nso_za", "whisper": None, "mms": "nso", "unit": "words", "slug": "sesotho", "note": "FLEURS has Northern Sotho, not a separate Sesotho split."},
    {"name": "Chichewa", "fleurs": "ny_mw", "whisper": None, "mms": "nya", "unit": "words", "slug": "chichewa", "note": ""},
    {"name": "Wolof", "fleurs": "wo_sn", "whisper": None, "mms": "wol", "unit": "words", "slug": "wolof", "note": ""},
    {"name": "Zulu", "fleurs": "zu_za", "whisper": None, "mms": "zul", "unit": "words", "slug": "zulu", "note": ""},
    {"name": "Luganda", "fleurs": "lg_ug", "whisper": None, "mms": "lug", "unit": "words", "slug": "luganda", "note": ""},
)

BY_SLUG = {row["slug"]: row for row in LANGUAGES}
BY_WHISPER = {row["whisper"]: row for row in LANGUAGES if row["whisper"]}


def spec_for(key: str) -> dict:
    """Return the language row for a slug or a Whisper code."""
    if key in BY_SLUG:
        return BY_SLUG[key]
    if key in BY_WHISPER:
        return BY_WHISPER[key]
    raise SystemExit(f"error: unknown language {key}")


def folder_for(spec: dict) -> Path:
    """Return the local FLEURS folder for this language."""
    return ROOT / "data" / "raw" / f"fleurs_{spec['fleurs']}"


def report_path(spec: dict) -> Path:
    """Return the check file for this language."""
    return ROOT / "docs" / "checks" / f"{spec['slug']}_pack_check.txt"


def download(url: str, destination: Path) -> None:
    """Download one file, unless it is already on disk."""
    if destination.exists() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"download {url}", file=sys.stderr)
    urllib.request.urlretrieve(url, partial)
    partial.replace(destination)


def fleurs_rows(spec: dict) -> list[tuple[str, str, str]]:
    """Return the first recording of each FLEURS sentence, with its transcript."""
    table = folder_for(spec) / "test.tsv"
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


def wanted_clips(spec: dict, limit: int) -> list[tuple[str, str]]:
    """Return the filename and transcript for the first clips of this language."""
    rows = fleurs_rows(spec)[:limit]
    if len(rows) < limit:
        raise SystemExit(f"error: {spec['name']} has {len(rows)} sentences, need {limit}")
    return [(filename, transcript) for _sentence_id, filename, transcript in rows]


def clip_path(spec: dict, filename: str) -> Path | None:
    """Return the wav path when that recording is already unpacked."""
    audio = folder_for(spec) / "audio"
    if not audio.exists():
        return None
    return next(audio.rglob(filename), None)


def fetch_language(spec: dict, limit: int) -> None:
    """Download the test table and keep only the clips this check scores."""
    folder = folder_for(spec)
    folder.mkdir(parents=True, exist_ok=True)
    download(f"{FLEURS_BASE}/{spec['fleurs']}/test.tsv", folder / "test.tsv")
    wanted = wanted_clips(spec, limit)
    missing = [filename for filename, _transcript in wanted if clip_path(spec, filename) is None]
    if not missing:
        print(f"{spec['name']}: {limit} clips already on disk", file=sys.stderr)
        return
    archive = folder / "test.tar.gz"
    download(f"{FLEURS_BASE}/{spec['fleurs']}/audio/test.tar.gz", archive)
    audio = folder / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    needed = set(missing)
    # Unpack only the recordings this check scores, then drop the archive.
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if name not in needed or not member.isfile():
                continue
            target = audio / "test" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise SystemExit(f"error: could not read {member.name}")
            target.write_bytes(source.read())
            needed.remove(name)
            if not needed:
                break
    archive.unlink(missing_ok=True)
    still_missing = [filename for filename, _transcript in wanted if clip_path(spec, filename) is None]
    if still_missing:
        raise SystemExit(f"error: {spec['name']} is missing {still_missing[0]}")
    print(f"{spec['name']}: kept {limit} clips", file=sys.stderr)


def clips_for(spec: dict, limit: int) -> list[tuple[Path, str]]:
    """Return the wav and transcript for each scored clip."""
    chosen = []
    for filename, transcript in wanted_clips(spec, limit):
        wav = clip_path(spec, filename)
        if wav is None:
            raise SystemExit(f"error: missing {spec['name']} audio {filename}")
        chosen.append((wav, transcript))
    return chosen


def already_scored(spec: dict, limit: int) -> bool:
    """True when this language already has a finished check file."""
    path = report_path(spec)
    if not path.exists():
        return False
    return f"Clips: {limit}" in path.read_text()


class Reader:
    """Whisper small, or the MMS adapter named for this language."""

    def __init__(self):
        """Start with no model loaded."""
        self._whisper = None
        self._mms = None

    def text(self, spec: dict, wav: Path) -> tuple[str, str]:
        """Return the transcript and the language code the recognizer used."""
        audio = load_audio(wav)
        if spec["whisper"]:
            if self._whisper is None:
                self._whisper = load_model("small")
            segments, info = transcribe(self._whisper, audio, spec["whisper"])
            detected = info.language
        else:
            if self._mms is None:
                from cwlib.specialist import Specialist
                self._mms = Specialist()
            language = Language(
                spec["mms"], spec["name"], "Country", "mms", mms_lang=spec["mms"],
            )
            segments, info = self._mms.transcribe(language, audio)
            detected = info.language
        return " ".join(segment["text"] for segment in segments if segment["text"]), detected


def model_line(spec: dict) -> str:
    """Return the model sentence written at the top of the check file."""
    if spec["whisper"]:
        return f"Model: Whisper small, language set to {spec['name']}. Lip reading off."
    return f"Model: MMS adapter {spec['mms']}. Lip reading off."


def run_language(reader: Reader, spec: dict, limit: int) -> dict:
    """Score one language and write its check file."""
    clips = clips_for(spec, limit)
    errors = 0
    units = 0
    lines = []
    # Score each clip and keep a running error rate.
    for clip_number, (wav, reference) in enumerate(clips, 1):
        hypothesis, detected = reader.text(spec, wav)
        clip_errors, clip_units = score(spec["unit"], hypothesis, reference)
        errors += clip_errors
        units += clip_units
        rate = errors / max(1, units)
        print(
            f"{spec['name']} [{clip_number}/{len(clips)}] {wav.name} {clip_errors}/{clip_units}  running {rate:.1%}  lang {detected}",
            file=sys.stderr,
        )
        lines.append(f"{wav.name}\t{clip_errors}\t{clip_units}\t{detected}")

    label = "Characters wrong" if spec["unit"] == "characters" else "Words wrong"
    unit_note = (
        "Characters wrong ignores spaces and punctuation. Lower is better."
        if spec["unit"] == "characters"
        else f"{label} keeps the letters of that language. Lower is better."
    )
    source = (
        f"FLEURS {spec['name']} test ({spec['fleurs']}), one recording of each of the first {len(clips)} sentence IDs."
    )
    if spec["note"]:
        source = f"{source} {spec['note']}"
    report = [
        f"{spec['name']} language pack check.",
        f"Speech: {source}",
        model_line(spec),
        unit_note,
        "A space beside an apostrophe is not an error. A digit and a spoken number are different words.",
        "Confidence is not scored here. The English confidence file was fitted on English clips.",
        "",
        f"Clips: {len(clips)}",
        f"{label}: {errors / max(1, units):.1%} ({errors} of {units})",
        "",
        f"clip\terrors\t{spec['unit']}\tlanguage",
        *lines,
        "",
    ]
    path = report_path(spec)
    path.write_text("\n".join(report))
    print(path)
    return {
        "name": spec["name"],
        "unit": spec["unit"],
        "clips": len(clips),
        "errors": errors,
        "units": units,
        "rate": errors / max(1, units),
    }


def chosen_languages(args: argparse.Namespace) -> list[dict]:
    """Return the languages named on the command line."""
    if args.language:
        return [spec_for(args.language)]
    if args.whisper:
        return [row for row in LANGUAGES if row["whisper"]]
    if args.mms:
        return [row for row in LANGUAGES if row["mms"]]
    return list(LANGUAGES)


def main() -> int:
    """Fetch clips, or score the languages named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", help="one language slug or Whisper code, e.g. german or de")
    parser.add_argument("--whisper", action="store_true", help="score the languages Whisper small already has")
    parser.add_argument("--mms", action="store_true", help="score the FLEURS languages that use an MMS adapter")
    parser.add_argument("--fetch", action="store_true", help="download the 40 clips and do not score")
    parser.add_argument("--clips", type=int, default=N_CLIPS)
    parser.add_argument("--force", action="store_true", help="score again even when a check file already exists")
    args = parser.parse_args()
    modes = sum(bool(flag) for flag in (args.language, args.whisper, args.mms, args.fetch))
    if args.fetch and args.language:
        languages = [spec_for(args.language)]
    elif modes == 1:
        languages = chosen_languages(args) if not args.fetch else list(LANGUAGES)
    else:
        raise SystemExit("error: pass --fetch, --whisper, --mms, or --language")

    if args.fetch:
        for spec in languages:
            fetch_language(spec, args.clips)
        return 0

    reader = Reader()
    for spec in languages:
        if not args.force and already_scored(spec, args.clips):
            print(f"{spec['name']}: already scored", file=sys.stderr)
            continue
        fetch_language(spec, args.clips)
        run_language(reader, spec, args.clips)
    return 0


if __name__ == "__main__":
    sys.exit(main())
