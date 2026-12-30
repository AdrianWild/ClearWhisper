#!/usr/bin/env python3
"""How often the right word is already in the alternate list.

For each recognised word that lines up with a reference word:
  * top: the transcript word is the reference word
  * recovered: the transcript word is wrong, and the reference word is one of
    the alternates from Whisper, or from a lip word at the same time
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.pipeline import Models, audio_path, lip_path  # noqa: E402
from tools.eval_confidence import MEDIA, norm_tokens  # noqa: E402


def aligned_pairs(hypothesis: list[dict], reference: list[dict]):
    """Pair words where a stretch of the transcript lines up with a stretch of the reference."""
    import difflib

    hypothesis_text = [" ".join(norm_tokens(word["word"])) for word in hypothesis]
    reference_text = [" ".join(norm_tokens(word["word"])) for word in reference]
    matcher = difflib.SequenceMatcher(a=reference_text, b=hypothesis_text, autojunk=False)
    # Equal stretches, and replacements of the same length, pair word for word.
    for tag, reference_start, reference_end, hypothesis_start, hypothesis_end in matcher.get_opcodes():
        if tag == "equal" or (tag == "replace" and (reference_end - reference_start) == (hypothesis_end - hypothesis_start)):
            # Pair each matched word in this stretch.
            for offset in range(reference_end - reference_start):
                yield hypothesis[hypothesis_start + offset], reference[reference_start + offset]


def lip_words_near(word, lips, gap=0.6):
    """Return the lip words whose midpoint is within gap seconds of this word."""
    midpoint = (word["start"] + word["end"]) / 2
    return [lip for lip in lips if abs(((lip["start"] + lip["end"]) / 2) - midpoint) < gap]


def candidate_norms(word, lips):
    """Return the normalised forms of this word, its alternates, and the nearby lip words."""
    found = set(norm_tokens(word["word"]))
    # Each sound alternate is another candidate.
    for alternate in word.get("alternates") or []:
        found.update(norm_tokens(alternate["word"]))
    # A lip word near this time, and its alternates, are candidates too.
    for lip in lip_words_near(word, lips):
        found.update(norm_tokens(lip["word"]))
        # Add each alternate of this lip word.
        for alternate in lip.get("alternates") or []:
            found.update(norm_tokens(alternate["word"]))
    found.discard("")
    return found


def overlapping(reference_word, words, gap=0.35):
    """Return the recognised words that cover the reference word's midpoint, allowing a small gap."""
    midpoint = (reference_word["start"] + reference_word["end"]) / 2
    return [word for word in words if word["start"] - gap <= midpoint <= word["end"] + gap]


def main() -> None:
    """Count how often a wrong word's reference is among the alternates."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--max-clips", type=int, default=8)
    parser.add_argument("--lips", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    models = Models()
    lines = ["Alternate-word check", ""]
    totals = {"matched": 0, "wrong": 0, "recovered": 0, "audio_only": 0}
    # Each folder is scored on up to --max-clips clips that have reference word times.
    for folder in args.folders:
        clips = sorted(path for path in folder.glob("*") if path.suffix.lower() in MEDIA
                       and path.with_suffix(".ref_words.json").exists())[: args.max_clips]
        matched = wrong = recovered = audio_only = 0
        # Compare each clip's recognised words with its reference words.
        for clip in clips:
            words, _, _, _ = audio_path(clip, models, "en")
            lips = lip_path(clip, models)[0] if args.lips else []
            reference = json.loads(clip.with_suffix(".ref_words.json").read_text())
            # Each reference word is checked against the recognised words that cover it.
            for reference_word in reference:
                near = overlapping(reference_word, words)
                # A reference word with no recognised word nearby is not counted.
                if not near:
                    continue
                matched += 1
                wanted = set(norm_tokens(reference_word["word"]))
                heard = set()
                sound_candidates = set()
                both_candidates = set()
                # Gather the heard word, the sound alternates, and the lip alternates.
                for hypothesis in near:
                    heard.update(norm_tokens(hypothesis["word"]))
                    sound_candidates.update(norm_tokens(hypothesis["word"]))
                    # Add each alternate of this sound word.
                    for alternate in hypothesis.get("alternates") or []:
                        sound_candidates.update(norm_tokens(alternate["word"]))
                    both_candidates |= candidate_norms(hypothesis, lips)
                # A reference word that was heard is not a wrong word.
                if wanted and wanted <= heard:
                    continue
                wrong += 1
                # The sound alternates recover the word when they contain every reference token.
                if wanted and wanted <= sound_candidates:
                    audio_only += 1
                # The sound or lip alternates recover the word the same way.
                if wanted and wanted <= both_candidates:
                    recovered += 1
            print(f"{folder.name}/{clip.stem}: {len(words)} words", file=sys.stderr)
        lines.append(
            f"  {folder}: {matched} matched words, {wrong} wrong, "
            f"{audio_only} of those wrong words are in the sound alternates, "
            f"{recovered} are in the sound or lip alternates"
        )
        # Add this folder's counts to the overall totals.
        for key, value in (("matched", matched), ("wrong", wrong), ("recovered", recovered), ("audio_only", audio_only)):
            totals[key] += value
    share = totals["recovered"] / totals["wrong"] if totals["wrong"] else 0.0
    lines += ["", f"  all: {totals['wrong']} wrong words, {totals['recovered']} recoverable "
              f"({share:.0%}) from alternates"]
    report = "\n".join(lines)
    print(report)
    # Write the same report when a path was given.
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
