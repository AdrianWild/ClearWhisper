#!/usr/bin/env python3
"""How often the right word is already in the alternate list.

For each recognised word that lines up with a reference word:
  * top: the transcript word is the reference word
  * recovered: the transcript word is wrong, and the reference word is one of
    the alternates from Whisper, or from a lip word at the same time
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.nbest import norm  # noqa: E402
from cwlib.pipeline import Models, audio_path, lip_path  # noqa: E402
from tools.eval_confidence import MEDIA, norm_tokens  # noqa: E402


def aligned_pairs(hyp: list[dict], ref: list[dict]):
    """Pair words where a stretch of the transcript lines up with a stretch of the reference."""
    import difflib

    hs = [" ".join(norm_tokens(w["word"])) for w in hyp]
    rs = [" ".join(norm_tokens(w["word"])) for w in ref]
    matcher = difflib.SequenceMatcher(a=rs, b=hs, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal" or (tag == "replace" and (i2 - i1) == (j2 - j1)):
            for k in range(i2 - i1):
                yield hyp[j1 + k], ref[i1 + k]


def lip_words_near(word, lips, gap=0.6):
    mid = (word["start"] + word["end"]) / 2
    return [lip for lip in lips if abs(((lip["start"] + lip["end"]) / 2) - mid) < gap]


def candidate_norms(word, lips):
    found = set(norm_tokens(word["word"]))
    for alt in word.get("alternates") or []:
        found.update(norm_tokens(alt["word"]))
    for lip in lip_words_near(word, lips):
        found.update(norm_tokens(lip["word"]))
        for alt in lip.get("alternates") or []:
            found.update(norm_tokens(alt["word"]))
    found.discard("")
    return found


def overlapping(ref_word, words, gap=0.35):
    mid = (ref_word["start"] + ref_word["end"]) / 2
    return [w for w in words if w["start"] - gap <= mid <= w["end"] + gap]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--max-clips", type=int, default=8)
    ap.add_argument("--lips", action="store_true")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    models = Models()
    lines = ["Alternate-word check", ""]
    totals = {"matched": 0, "wrong": 0, "recovered": 0, "audio_only": 0}
    for folder in args.folders:
        clips = sorted(f for f in folder.glob("*") if f.suffix.lower() in MEDIA
                       and f.with_suffix(".ref_words.json").exists())[: args.max_clips]
        matched = wrong = recovered = audio_only = 0
        for clip in clips:
            words, _, _, _ = audio_path(clip, models, "en")
            lips = lip_path(clip, models)[0] if args.lips else []
            ref = __import__("json").loads(clip.with_suffix(".ref_words.json").read_text())
            for ref_word in ref:
                near = overlapping(ref_word, words)
                if not near:
                    continue
                matched += 1
                want = set(norm_tokens(ref_word["word"]))
                heard = set()
                audio_cands = set()
                both = set()
                for hyp in near:
                    heard.update(norm_tokens(hyp["word"]))
                    audio_cands.update(norm_tokens(hyp["word"]))
                    for alt in hyp.get("alternates") or []:
                        audio_cands.update(norm_tokens(alt["word"]))
                    both |= candidate_norms(hyp, lips)
                if want and want <= heard:
                    continue
                wrong += 1
                if want and want <= audio_cands:
                    audio_only += 1
                if want and want <= both:
                    recovered += 1
            print(f"{folder.name}/{clip.stem}: {len(words)} words", file=sys.stderr)
        lines.append(
            f"  {folder}: {matched} matched words, {wrong} wrong, "
            f"{audio_only} of those wrong words are in the sound alternates, "
            f"{recovered} are in the sound or lip alternates"
        )
        for key, value in (("matched", matched), ("wrong", wrong), ("recovered", recovered), ("audio_only", audio_only)):
            totals[key] += value
    share = totals["recovered"] / totals["wrong"] if totals["wrong"] else 0.0
    lines += ["", f"  all: {totals['wrong']} wrong words, {totals['recovered']} recoverable "
              f"({share:.0%}) from alternates"]
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
