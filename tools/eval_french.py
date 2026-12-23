#!/usr/bin/env python3
"""Score the French language pack on FLEURS test clips.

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
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    text = re.sub(r"[^\w' ]+", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    # Whisper writes "l 'un"; the reference writes "l'un". Treat those as the same word.
    text = re.sub(r"\s*'\s*", "'", text)
    return [t.strip("'") for t in text.split() if t.strip("'")]


def words_wrong(hyp: list[str], ref: str) -> tuple[int, int]:
    ref_toks = french_tokens(ref)
    hyp_toks = []
    for word in hyp:
        hyp_toks.extend(french_tokens(word))
    n, m = len(ref_toks), len(hyp_toks)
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
                d[i - 1][j - 1] + (ref_toks[i - 1] != hyp_toks[j - 1]),
            )
    return d[n][m], n


def clips(limit: int) -> list[tuple[Path, str]]:
    chosen = []
    seen = set()
    for line in TSV.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        sentence_id, filename, _raw, transcript = parts[0], parts[1], parts[2], parts[3]
        if sentence_id in seen:
            continue
        wav = next(AUDIO.rglob(filename), None)
        if wav is None or not transcript.strip():
            continue
        seen.add(sentence_id)
        chosen.append((wav, transcript.strip()))
        if len(chosen) >= limit:
            break
    if len(chosen) < limit:
        raise SystemExit(f"error: found only {len(chosen)} French clips")
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--clips", type=int, default=N_CLIPS)
    args = parser.parse_args()

    picked = clips(args.clips)
    model = load_model("small")
    errors = 0
    words = 0
    lines = []
    for i, (wav, ref) in enumerate(picked, 1):
        audio = load_audio(wav)
        segs, info = transcribe(model, audio, "fr")
        hyp = [w["word"] for s in segs for w in s["words"]]
        err, n = words_wrong(hyp, ref)
        errors += err
        words += n
        rate = errors / max(1, words)
        print(f"[{i}/{len(picked)}] {wav.name} {err}/{n}  running {rate:.1%}  lang {info.language}", file=sys.stderr)
        lines.append(f"{wav.name}\t{err}\t{n}\t{info.language}")

    report = [
        "French language pack check.",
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
