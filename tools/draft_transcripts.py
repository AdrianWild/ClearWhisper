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


def ts(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--model", default="medium")
    ap.add_argument("--language", default=None, help="e.g. en; default auto-detect per clip")
    ap.add_argument("--flag-below", type=float, default=70.0, help="list words under this confidence %%")
    ap.add_argument("--redo", action="store_true", help="overwrite existing drafts")
    args = ap.parse_args()

    clips = sorted(f for f in args.folder.rglob("*") if f.suffix.lower() in MEDIA)
    todo = [c for c in clips if not c.with_suffix(".txt").exists()
            and (args.redo or not c.with_suffix(".draft.txt").exists())]
    print(f"{len(clips)} clips found, {len(clips) - len(todo)} already transcribed or drafted, "
          f"{len(todo)} to draft", file=sys.stderr)
    if not todo:
        return

    model = None
    for k, clip in enumerate(todo, 1):
        if not has_audio_stream(clip):
            print(f"[{k}/{len(todo)}] {clip.name}: no audio track, skipped (needs a fully hand-typed transcript)",
                  file=sys.stderr)
            continue
        model = model or load_model(args.model)
        segs, info = transcribe_words(model, clip, args.language)
        clip.with_suffix(".draft.txt").write_text("\n".join(s["text"] for s in segs) + "\n")
        flagged = [w for s in segs for w in s["words"] if w["probability"] * 100 < args.flag_below]
        lines = [f"# {clip.name}: {len(flagged)} words under {args.flag_below:.0f}% confidence "
                 f"(language {info.language}, {ts(info.duration)} long)"]
        lines += [f"{ts(w['start'])}  {w['probability'] * 100:5.1f}%  {w['word']}" for w in flagged]
        clip.with_suffix(".check.txt").write_text("\n".join(lines) + "\n")
        print(f"[{k}/{len(todo)}] {clip.name}: {sum(len(s['words']) for s in segs)} words, "
              f"{len(flagged)} flagged", file=sys.stderr)


if __name__ == "__main__":
    main()
