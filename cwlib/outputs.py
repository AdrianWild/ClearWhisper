"""Output writers: transcript, per-word JSONL, quality JSONL, WebVTT, SRT, NIST CTM."""
from __future__ import annotations

import json
from pathlib import Path

MAX_CUE_SEC = 6.0
MAX_CUE_CHARS = 84
CUE_GAP = 0.8


def _timestamp(seconds: float, separator: str = ".") -> str:
    """Hours, minutes, seconds, and milliseconds for a subtitle time."""
    hours, rest = divmod(max(seconds, 0.0), 3600)
    minutes, whole_seconds = divmod(rest, 60)
    milliseconds = int(round((whole_seconds - int(whole_seconds)) * 1000))
    return (f"{int(hours):02d}:{int(minutes):02d}:{int(whole_seconds):02d}"
            f"{separator}{milliseconds:03d}")


def cues(words: list[dict]) -> list[list[dict]]:
    """Group words into subtitle cues: break at pauses, speaker changes, length."""
    cues_out, current = [], []
    # Each word joins the current cue, or starts a new one at a pause, a speaker change, or the length limit.
    for word in words:
        if current:
            text_length = sum(len(kept["word"]) + 1 for kept in current)
            pause = word["start"] - current[-1]["end"] > CUE_GAP
            too_long = word["end"] - current[0]["start"] > MAX_CUE_SEC
            too_wide = text_length + len(word["word"]) > MAX_CUE_CHARS
            speaker_changed = word.get("speaker") != current[-1].get("speaker")
            if pause or too_long or too_wide or speaker_changed:
                cues_out.append(current)
                current = []
        current.append(word)
    # The last cue is kept when the file ends inside it.
    if current:
        cues_out.append(current)
    return cues_out


def _line(cue: list[dict]) -> str:
    """Return one transcript line, with the speaker when the cue has one."""
    text = " ".join(word["word"] for word in cue)
    speaker = cue[0].get("speaker")
    return f"{speaker}: {text}" if speaker else text


def write_txt(path: Path, words: list[dict]):
    """Plain transcript, one pause-separated phrase per line."""
    path.write_text("".join(_line(cue) + "\n" for cue in cues(words)))


def write_words(path: Path, words: list[dict]):
    """One JSON object per word. Confidence values are written as percentages."""
    keys = ["word", "start", "end", "confidence", "confidence_audio", "confidence_lips", "confidence_raw",
            "source", "speaker", "face_track", "segment", "aligned", "replaced_audio",
            "original", "confidence_original", "suggested", "alternates"]
    with path.open("w") as output:
        # Each word is written as one JSON line, with confidence as a percentage.
        for word in words:
            record = {}
            # Only the known keys that this word actually has are written.
            for key in keys:
                if key in word and word[key] is not None:
                    value = word[key]
                    if key.startswith("confidence"):
                        value = round(float(value) * 100, 1)
                    elif key in ("start", "end"):
                        value = round(float(value), 3)
                    record[key] = value
            output.write(json.dumps(record) + "\n")


def write_quality(path: Path, regions: list[dict], mismatches: list[dict]):
    """Quality stretches, then mismatch records, one JSON object per line."""
    with path.open("w") as output:
        # Each quality stretch is written first.
        for region in regions:
            output.write(json.dumps(dict(region, type="quality")) + "\n")
        # Each mismatch follows, with agreement as a percentage.
        for mismatch in mismatches:
            record = {"type": "mismatch", "kind": mismatch.get("kind", "low_agreement"),
                      "start": round(mismatch["start"], 2), "end": round(mismatch["end"], 2),
                      "agreement": round(mismatch["agreement"] * 100, 1)}
            output.write(json.dumps(record) + "\n")


def write_vtt(path: Path, words: list[dict]):
    """WebVTT; each word carries an inline <timestamp> tag (karaoke-style)."""
    lines = ["WEBVTT", ""]
    # Each cue becomes a time line and a line of words with inline timestamps.
    for cue in cues(words):
        lines.append(f"{_timestamp(cue[0]['start'])} --> {_timestamp(cue[-1]['end'])}")
        speaker = cue[0].get("speaker")
        parts = [f"<v {speaker}>"] if speaker else []
        # The first word has no timestamp tag. Each later word carries its start time.
        for word_index, word in enumerate(cue):
            parts.append(("" if word_index == 0 else f"<{_timestamp(word['start'])}>") + word["word"])
        lines.append(" ".join(parts))
        lines.append("")
    path.write_text("\n".join(lines))


def write_srt(path: Path, words: list[dict]):
    """SubRip subtitles, one cue per pause-separated phrase."""
    lines = []
    # Each cue is numbered, then given its times and its text.
    for cue_number, cue in enumerate(cues(words), 1):
        lines += [str(cue_number),
                  f"{_timestamp(cue[0]['start'], ',')} --> {_timestamp(cue[-1]['end'], ',')}",
                  _line(cue), ""]
    path.write_text("\n".join(lines))


def write_ctm(path: Path, words: list[dict], file_id: str):
    """NIST CTM: <file> <channel> <start> <duration> <word> <confidence 0..1>."""
    with path.open("w") as output:
        # Each word is one CTM line: file, channel, start, duration, word, confidence.
        for word in words:
            duration = max(0.0, word["end"] - word["start"])
            output.write(f"{file_id} 1 {word['start']:.3f} {duration:.3f} {word['word']} "
                         f"{float(word['confidence']):.3f}\n")


WRITERS = {"txt": ".txt", "jsonl": ".words.jsonl", "quality": ".quality.jsonl",
           "vtt": ".vtt", "srt": ".srt", "ctm": ".ctm"}


def write_all(out_dir: Path, stem: str, formats: list[str], words, regions, mismatches) -> list[Path]:
    """Write each requested format next to the input name and return the paths."""
    paths = []
    # Each requested format is written with the name that format uses.
    for format_name in formats:
        path = out_dir / f"{stem}{WRITERS[format_name]}"
        if format_name == "txt":
            write_txt(path, words)
        elif format_name == "jsonl":
            write_words(path, words)
        elif format_name == "quality":
            write_quality(path, regions, mismatches)
        elif format_name == "vtt":
            write_vtt(path, words)
        elif format_name == "srt":
            write_srt(path, words)
        elif format_name == "ctm":
            write_ctm(path, words, stem)
        paths.append(path)
    return paths
