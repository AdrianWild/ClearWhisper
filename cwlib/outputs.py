"""Output writers: transcript, per-word JSONL, quality JSONL, WebVTT, SRT, NIST CTM."""
from __future__ import annotations

import json
from pathlib import Path

MAX_CUE_SEC = 6.0
MAX_CUE_CHARS = 84
CUE_GAP = 0.8


def _ts(t: float, sep: str = ".") -> str:
    h, r = divmod(max(t, 0.0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}{sep}{int(round((s - int(s)) * 1000)):03d}"


def cues(words: list[dict]) -> list[list[dict]]:
    """Group words into subtitle cues: break at pauses, speaker changes, length."""
    out, cur = [], []
    for w in words:
        if cur:
            text_len = sum(len(x["word"]) + 1 for x in cur)
            if (w["start"] - cur[-1]["end"] > CUE_GAP or w["end"] - cur[0]["start"] > MAX_CUE_SEC
                    or text_len + len(w["word"]) > MAX_CUE_CHARS or w.get("speaker") != cur[-1].get("speaker")):
                out.append(cur)
                cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def _line(cue: list[dict]) -> str:
    text = " ".join(w["word"] for w in cue)
    spk = cue[0].get("speaker")
    return f"{spk}: {text}" if spk else text


def write_txt(path: Path, words: list[dict]):
    """Plain transcript, one pause-separated phrase per line."""
    path.write_text("".join(_line(c) + "\n" for c in cues(words)))


def write_words(path: Path, words: list[dict]):
    """One JSON object per word. Confidence values are written as percentages."""
    keys = ["word", "start", "end", "confidence", "confidence_audio", "confidence_lips", "confidence_raw",
            "source", "speaker", "face_track", "segment", "aligned", "replaced_audio",
            "original", "confidence_original", "suggested", "alternates"]
    with path.open("w") as f:
        for w in words:
            rec = {}
            for k in keys:
                if k in w and w[k] is not None:
                    v = w[k]
                    if k.startswith("confidence"):
                        v = round(float(v) * 100, 1)
                    elif k in ("start", "end"):
                        v = round(float(v), 3)
                    rec[k] = v
            f.write(json.dumps(rec) + "\n")


def write_quality(path: Path, regions: list[dict], mismatches: list[dict]):
    """Quality stretches, then mismatch records, one JSON object per line."""
    with path.open("w") as f:
        for r in regions:
            f.write(json.dumps(dict(r, type="quality")) + "\n")
        for m in mismatches:
            rec = {"type": "mismatch", "kind": m.get("kind", "low_agreement"),
                   "start": round(m["start"], 2), "end": round(m["end"], 2),
                   "agreement": round(m["agreement"] * 100, 1)}
            f.write(json.dumps(rec) + "\n")


def write_vtt(path: Path, words: list[dict]):
    """WebVTT; each word carries an inline <timestamp> tag (karaoke-style)."""
    lines = ["WEBVTT", ""]
    for c in cues(words):
        lines.append(f"{_ts(c[0]['start'])} --> {_ts(c[-1]['end'])}")
        spk = c[0].get("speaker")
        parts = [f"<v {spk}>"] if spk else []
        for i, w in enumerate(c):
            parts.append(("" if i == 0 else f"<{_ts(w['start'])}>") + w["word"])
        lines.append(" ".join(parts))
        lines.append("")
    path.write_text("\n".join(lines))


def write_srt(path: Path, words: list[dict]):
    """SubRip subtitles, one cue per pause-separated phrase."""
    lines = []
    for k, c in enumerate(cues(words), 1):
        lines += [str(k), f"{_ts(c[0]['start'], ',')} --> {_ts(c[-1]['end'], ',')}", _line(c), ""]
    path.write_text("\n".join(lines))


def write_ctm(path: Path, words: list[dict], file_id: str):
    """NIST CTM: <file> <channel> <start> <duration> <word> <confidence 0..1>."""
    with path.open("w") as f:
        for w in words:
            f.write(f"{file_id} 1 {w['start']:.3f} {max(0.0, w['end'] - w['start']):.3f} {w['word']} "
                    f"{float(w['confidence']):.3f}\n")


WRITERS = {"txt": ".txt", "jsonl": ".words.jsonl", "quality": ".quality.jsonl",
           "vtt": ".vtt", "srt": ".srt", "ctm": ".ctm"}


def write_all(out_dir: Path, stem: str, formats: list[str], words, regions, mismatches) -> list[Path]:
    """Write each requested format next to the input name and return the paths."""
    paths = []
    for fmt in formats:
        p = out_dir / f"{stem}{WRITERS[fmt]}"
        if fmt == "txt":
            write_txt(p, words)
        elif fmt == "jsonl":
            write_words(p, words)
        elif fmt == "quality":
            write_quality(p, regions, mismatches)
        elif fmt == "vtt":
            write_vtt(p, words)
        elif fmt == "srt":
            write_srt(p, words)
        elif fmt == "ctm":
            write_ctm(p, words, stem)
        paths.append(p)
    return paths
