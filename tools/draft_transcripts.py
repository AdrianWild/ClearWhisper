#!/usr/bin/env python3
"""Make draft transcripts for hand correction (Phase 1).

For every video/audio file in a folder that does not yet have a reviewed
transcript (<clip>.txt), writes:
  <clip>.draft.txt   the machine draft. Correct it, then save it as <clip>.txt.
  <clip>.check.txt   the words the model was least sure of, with times, so you
                     know where to listen first.

Drafts are never used for scoring: tools/eval_confidence.py only reads <clip>.txt,
so a clip counts only after you have checked it and renamed the file.

Uses a larger model than the default (medium) because a better draft means less
correcting. Correct the whole draft anyway: a word the model was sure of can still
be wrong.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clearwhisper import has_audio_stream, load_model, transcribe_words  # noqa: E402

MEDIA = {".wav", ".mp3", ".m4a", ".aiff", ".flac", ".ogg", ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg"}


def format_timestamp(seconds: float) -> str:
    """Return seconds as minutes and seconds, for the check file."""
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes):02d}:{remainder:05.2f}"


def main() -> None:
    """Write a draft and a check file for each clip that has no reviewed transcript."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", default="medium")
    parser.add_argument("--language", default=None, help="e.g. en; default auto-detect per clip")
    parser.add_argument("--flag-below", type=float, default=70.0, help="list words under this confidence %%")
    parser.add_argument("--redo", action="store_true", help="overwrite existing drafts")
    args = parser.parse_args()

    clips = sorted(path for path in args.folder.rglob("*") if path.suffix.lower() in MEDIA)
    # A clip is drafted when it has no reviewed transcript, and either no draft yet or --redo.
    todo = [clip for clip in clips if not clip.with_suffix(".txt").exists()
            and (args.redo or not clip.with_suffix(".draft.txt").exists())]
    print(f"{len(clips)} clips found, {len(clips) - len(todo)} already transcribed or drafted, "
          f"{len(todo)} to draft", file=sys.stderr)
    # Nothing to draft means the folder is already done.
    if not todo:
        return

    model = None
    # Draft each clip that still needs a transcript.
    for clip_number, clip in enumerate(todo, 1):
        # A file with no sound track cannot be drafted from the sound.
        if not has_audio_stream(clip):
            print(f"[{clip_number}/{len(todo)}] {clip.name}: no audio track, skipped (needs a fully hand-typed transcript)",
                  file=sys.stderr)
            continue
        model = model or load_model(args.model)
        segments, info = transcribe_words(model, clip, args.language)
        clip.with_suffix(".draft.txt").write_text("\n".join(segment["text"] for segment in segments) + "\n")
        flagged = [word for segment in segments for word in segment["words"]
                   if word["probability"] * 100 < args.flag_below]
        lines = [f"# {clip.name}: {len(flagged)} words under {args.flag_below:.0f}% confidence "
                 f"(language {info.language}, {format_timestamp(info.duration)} long)"]
        lines += [f"{format_timestamp(word['start'])}  {word['probability'] * 100:5.1f}%  {word['word']}"
                  for word in flagged]
        clip.with_suffix(".check.txt").write_text("\n".join(lines) + "\n")
        print(f"[{clip_number}/{len(todo)}] {clip.name}: {sum(len(segment['words']) for segment in segments)} words, "
              f"{len(flagged)} flagged", file=sys.stderr)


if __name__ == "__main__":
    main()
