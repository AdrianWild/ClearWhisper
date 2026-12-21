#!/usr/bin/env python3
"""Import AMI Meeting Corpus meetings as labelled test clips.

AMI (Carletta et al. 2005; CC BY 4.0, https://groups.inf.ed.ac.uk/ami/):
four-person meetings, a close-up camera per person, close-talking and room
microphones, and human word-level transcripts with times.

Each meeting is cut into ~1-minute chunks, only at pauses where nobody is
mid-word. For each chunk, using the close-up camera of whoever talks most:
  data/real/clean/<meeting>_<n>.mp4       close-talking mics mixed (Mix-Headset)
  data/real/poor_audio/<meeting>_<n>.mp4  same video, distant room mic (Array1-01)
  data/real/no_audio/<meeting>_<n>.mp4    video only; only chunks where that
                                          person says >= 85% of the words, and the
                                          reference is just their words
Each with <clip>.txt (reference transcript) and <clip>.ref_words.json (word times
relative to the clip; AMI's times come from forced alignment of the human
transcript, so treat them as good, not perfect).

Fillers (um, uh, hmm, ...) and cut-off words are left out of the references,
because Whisper usually drops them and they would otherwise count as errors.
"""
from __future__ import annotations

import argparse
import json
import re
import wave
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

FILLERS = {"um", "uh", "mm", "hmm", "mm-hmm", "uh-huh", "er", "erm", "ah", "mm-mm", "uh-uh", "huh", "hm"}
NS = "{http://nite.sourceforge.net/}"


def load_words(ann: Path, meeting: str) -> list[dict]:
    words = []
    for f in sorted((ann / "words").glob(f"{meeting}.*.words.xml")):
        spk = f.name.split(".")[1]
        for el in ET.parse(f).getroot():
            if el.tag != "w" or el.get("punc") == "true" or el.get("trunc") == "true":
                continue
            text = (el.text or "").strip()
            if not text or el.get("starttime") is None or el.get("endtime") is None:
                continue
            words.append({"word": text, "start": float(el.get("starttime")), "end": float(el.get("endtime")),
                          "spk": spk, "filler": text.lower() in FILLERS})
    return sorted(words, key=lambda w: w["start"])


def speaker_cameras(ann: Path, meeting: str) -> dict[str, str]:
    root = ET.parse(ann / "corpusResources" / "meetings.xml").getroot()
    for m in root.iter("meeting"):
        if m.get("observation") == meeting:
            return {s.get("nxt_agent"): s.get("camera") for s in m.iter("speaker")}
    raise SystemExit(f"{meeting} not in meetings.xml")


def make_chunks(words: list[dict], target: float, min_gap: float) -> list[tuple[float, float]]:
    """Cut points at gaps >= min_gap where no word (any speaker) is in progress."""
    chunks, start, busy_until = [], 0.0, 0.0
    for i, w in enumerate(words):
        if i > 0 and w["start"] - busy_until >= min_gap and busy_until - start >= target:
            cut = (busy_until + w["start"]) / 2
            chunks.append((start, cut))
            start = cut
        busy_until = max(busy_until, w["end"])
    chunks.append((start, busy_until + 0.5))
    return chunks


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype={2: "<i2", 4: "<i4"}[sw])
    x = data.reshape(-1, ch).mean(axis=1).astype(np.float32) / (2 ** (8 * sw - 1))
    return x, sr


class ClipWriter:
    def __init__(self, path: Path, width: int, height: int, fps: Fraction, audio: np.ndarray | None, sr: int):
        self.out = av.open(str(path), "w")
        self.fps = Fraction(fps)
        self.v = self.out.add_stream("libx264", rate=self.fps)
        self.v.width, self.v.height, self.v.pix_fmt = width, height, "yuv420p"
        self.v.options = {"crf": "20", "preset": "veryfast"}
        self.n = 0
        self.audio, self.sr = audio, sr
        if audio is not None:
            self.a = self.out.add_stream("aac", rate=sr)
            self.a.layout = "mono"

    def add(self, frame: av.VideoFrame):
        f = frame.reformat(format="yuv420p")
        f.pts, f.time_base = self.n, 1 / self.fps
        self.n += 1
        for p in self.v.encode(f):
            self.out.mux(p)

    def close(self):
        for p in self.v.encode():
            self.out.mux(p)
        if self.audio is not None:
            step = self.a.codec_context.frame_size or 1024
            for s in range(0, len(self.audio), step):
                af = av.AudioFrame.from_ndarray(np.ascontiguousarray(self.audio[None, s:s + step]),
                                                format="fltp", layout="mono")
                af.sample_rate, af.pts, af.time_base = self.sr, s, Fraction(1, self.sr)
                for p in self.a.encode(af):
                    self.out.mux(p)
            for p in self.a.encode():
                self.out.mux(p)
        self.out.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meetings", nargs="+")
    ap.add_argument("--raw", type=Path, default=Path("data/raw/ami"))
    ap.add_argument("--ann", type=Path, default=Path("data/raw/ami/annotations/manual"))
    ap.add_argument("--out", type=Path, default=Path("data/real"))
    ap.add_argument("--chunk", type=float, default=60.0, help="target chunk length, seconds")
    ap.add_argument("--min-words", type=int, default=25)
    ap.add_argument("--solo-share", type=float, default=0.85)
    args = ap.parse_args()

    for meeting in args.meetings:
        src = args.raw / meeting
        words = load_words(args.ann, meeting)
        cams = speaker_cameras(args.ann, meeting)
        clean, sr = read_wav(src / f"{meeting}.Mix-Headset.wav")
        far, sr2 = read_wav(src / f"{meeting}.Array1-01.wav")
        assert sr == sr2, "sample rates differ"
        chunks = make_chunks(words, args.chunk, 0.4)

        # Plan each chunk: who to film, which outputs.
        plans = []
        for idx, (t0, t1) in enumerate(chunks):
            cw = [w for w in words if w["start"] >= t0 and w["end"] <= t1 and not w["filler"]]
            if len(cw) < args.min_words:
                continue
            spk, n = Counter(w["spk"] for w in cw).most_common(1)[0]
            plans.append({"name": f"{meeting}_{idx:02d}", "t0": t0, "t1": t1, "words": cw, "spk": spk,
                          "solo": n / len(cw) >= args.solo_share})

        # One pass per camera through its video, feeding frames to the clips that use it.
        for cam in sorted({cams[p["spk"]] for p in plans}):
            todo = [p for p in plans if cams[p["spk"]] == cam]
            with av.open(str(src / f"{meeting}.{cam}.avi")) as vin:
                vs = vin.streams.video[0]
                fps = vs.average_rate or Fraction(25)
                writers = []  # (t0, t1, [writers])
                for p in todo:
                    a0, a1 = int(p["t0"] * sr), int(p["t1"] * sr)
                    ws = []
                    variants = [("clean", clean[a0:a1], p["words"]), ("poor_audio", far[a0:a1], p["words"])]
                    if p["solo"]:
                        variants.append(("no_audio", None, [w for w in p["words"] if w["spk"] == p["spk"]]))
                    for folder, audio, ref in variants:
                        d = args.out / folder
                        d.mkdir(parents=True, exist_ok=True)
                        ws.append(ClipWriter(d / f"{p['name']}.mp4", vs.codec_context.width,
                                             vs.codec_context.height, fps, audio, sr))
                        (d / f"{p['name']}.txt").write_text(" ".join(w["word"] for w in ref) + "\n")
                        (d / f"{p['name']}.ref_words.json").write_text(json.dumps(
                            [{"word": w["word"], "start": round(w["start"] - p["t0"], 3),
                              "end": round(w["end"] - p["t0"], 3), "speaker": w["spk"]} for w in ref],
                            indent=1) + "\n")
                    writers.append((p["t0"], p["t1"], ws))
                last_end = max(t1 for _, t1, _ in writers)
                for frame in vin.decode(vs):
                    t = float(frame.time)
                    if t > last_end:
                        break
                    for t0, t1, ws in writers:
                        if t0 <= t < t1:
                            for w in ws:
                                w.add(frame)
                for _, _, ws in writers:
                    for w in ws:
                        w.close()
            print(f"{meeting} {cam}: {len(todo)} chunks")
        print(f"{meeting}: {len(plans)} usable chunks of {len(chunks)}, "
              f"{sum(p['solo'] for p in plans)} also as no_audio")


if __name__ == "__main__":
    main()
