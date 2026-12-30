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
import wave
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

FILLERS = {"um", "uh", "mm", "hmm", "mm-hmm", "uh-huh", "er", "erm", "ah", "mm-mm", "uh-uh", "huh", "hm"}


def load_words(annotations: Path, meeting: str) -> list[dict]:
    """Return the meeting's words, with times and speaker, sorted by start time."""
    words = []
    # Each speaker has their own words file.
    for path in sorted((annotations / "words").glob(f"{meeting}.*.words.xml")):
        speaker = path.name.split(".")[1]
        # Keep spoken words that have times. Punctuation and cut-off words are left out.
        for element in ET.parse(path).getroot():
            if element.tag != "w" or element.get("punc") == "true" or element.get("trunc") == "true":
                continue
            text = (element.text or "").strip()
            # A word with no text or no times cannot be placed in a clip.
            if not text or element.get("starttime") is None or element.get("endtime") is None:
                continue
            words.append({"word": text, "start": float(element.get("starttime")), "end": float(element.get("endtime")),
                          "speaker": speaker, "filler": text.lower() in FILLERS})
    return sorted(words, key=lambda word: word["start"])


def speaker_cameras(annotations: Path, meeting: str) -> dict[str, str]:
    """Return the close-up camera of each speaker in this meeting."""
    root = ET.parse(annotations / "corpusResources" / "meetings.xml").getroot()
    # Find the meeting and read each speaker's camera.
    for meeting_element in root.iter("meeting"):
        if meeting_element.get("observation") == meeting:
            return {speaker.get("nxt_agent"): speaker.get("camera") for speaker in meeting_element.iter("speaker")}
    raise SystemExit(f"{meeting} not in meetings.xml")


def make_chunks(words: list[dict], target: float, min_gap: float) -> list[tuple[float, float]]:
    """Cut points at gaps >= min_gap where no word (any speaker) is in progress."""
    chunks, start, busy_until = [], 0.0, 0.0
    # A chunk ends at a pause after it has reached the target length.
    for index, word in enumerate(words):
        if index > 0 and word["start"] - busy_until >= min_gap and busy_until - start >= target:
            cut = (busy_until + word["start"]) / 2
            chunks.append((start, cut))
            start = cut
        busy_until = max(busy_until, word["end"])
    chunks.append((start, busy_until + 0.5))
    return chunks


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Return the wav as mono float samples, and its sample rate."""
    with wave.open(str(path)) as wav:
        sample_rate, channels, sample_width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype={2: "<i2", 4: "<i4"}[sample_width])
    samples = data.reshape(-1, channels).mean(axis=1).astype(np.float32) / (2 ** (8 * sample_width - 1))
    return samples, sample_rate


class ClipWriter:
    """Write one clip: the picture frames, and the sound when sound is given."""

    def __init__(self, path: Path, width: int, height: int, fps: Fraction, audio: np.ndarray | None, sample_rate: int):
        """Open the clip and add the picture stream, and the sound stream when there is sound."""
        self.output = av.open(str(path), "w")
        self.fps = Fraction(fps)
        self.video = self.output.add_stream("libx264", rate=self.fps)
        self.video.width, self.video.height, self.video.pix_fmt = width, height, "yuv420p"
        self.video.options = {"crf": "20", "preset": "veryfast"}
        self.frame_count = 0
        self.audio, self.sample_rate = audio, sample_rate
        # A clip with sound gets a mono audio stream.
        if audio is not None:
            self.sound = self.output.add_stream("aac", rate=sample_rate)
            self.sound.layout = "mono"

    def add(self, frame: av.VideoFrame):
        """Encode one picture frame."""
        picture = frame.reformat(format="yuv420p")
        picture.pts, picture.time_base = self.frame_count, 1 / self.fps
        self.frame_count += 1
        # Mux each packet the encoder produces for this frame.
        for packet in self.video.encode(picture):
            self.output.mux(packet)

    def close(self):
        """Flush the picture, write the sound, and close the clip."""
        # Flush the frames still held by the picture encoder.
        for packet in self.video.encode():
            self.output.mux(packet)
        # Write the sound in chunks of the encoder's frame size.
        if self.audio is not None:
            step = self.sound.codec_context.frame_size or 1024
            # Each chunk is one encoder frame of sound.
            for start in range(0, len(self.audio), step):
                audio_frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(self.audio[None, start:start + step]),
                                                         format="fltp", layout="mono")
                audio_frame.sample_rate, audio_frame.pts, audio_frame.time_base = self.sample_rate, start, Fraction(1, self.sample_rate)
                # Mux each packet the sound encoder produces for this chunk.
                for packet in self.sound.encode(audio_frame):
                    self.output.mux(packet)
            # Flush the sound still held by the encoder.
            for packet in self.sound.encode():
                self.output.mux(packet)
        self.output.close()


def main() -> None:
    """Cut each meeting into clips and write the clean, poor-sound, and picture-only copies."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("meetings", nargs="+")
    parser.add_argument("--raw", type=Path, default=Path("data/raw/ami"))
    parser.add_argument("--ann", type=Path, default=Path("data/raw/ami/annotations/manual"))
    parser.add_argument("--out", type=Path, default=Path("data/real"))
    parser.add_argument("--chunk", type=float, default=60.0, help="target chunk length, seconds")
    parser.add_argument("--min-words", type=int, default=25)
    parser.add_argument("--solo-share", type=float, default=0.85)
    args = parser.parse_args()

    # Each meeting is cut and written on its own.
    for meeting in args.meetings:
        source = args.raw / meeting
        words = load_words(args.ann, meeting)
        cameras = speaker_cameras(args.ann, meeting)
        clean, sample_rate = read_wav(source / f"{meeting}.Mix-Headset.wav")
        far, far_rate = read_wav(source / f"{meeting}.Array1-01.wav")
        assert sample_rate == far_rate, "sample rates differ"
        chunks = make_chunks(words, args.chunk, 0.4)

        # Plan each chunk: who to film, which outputs.
        plans = []
        # Plan each chunk: who to film, and which outputs.
        for index, (start, end) in enumerate(chunks):
            chunk_words = [word for word in words if word["start"] >= start and word["end"] <= end and not word["filler"]]
            # A chunk with too few words is left out.
            if len(chunk_words) < args.min_words:
                continue
            speaker, spoken = Counter(word["speaker"] for word in chunk_words).most_common(1)[0]
            plans.append({"name": f"{meeting}_{index:02d}", "start": start, "end": end, "words": chunk_words,
                          "speaker": speaker, "solo": spoken / len(chunk_words) >= args.solo_share})

        # One pass per camera through its video, feeding frames to the clips that use it.
        for camera in sorted({cameras[plan["speaker"]] for plan in plans}):
            todo = [plan for plan in plans if cameras[plan["speaker"]] == camera]
            with av.open(str(source / f"{meeting}.{camera}.avi")) as video_in:
                video_stream = video_in.streams.video[0]
                fps = video_stream.average_rate or Fraction(25)
                writers = []  # (start, end, [writers])
                # Open a writer and write the references for each clip that uses this camera.
                for plan in todo:
                    sample_start, sample_end = int(plan["start"] * sample_rate), int(plan["end"] * sample_rate)
                    clip_writers = []
                    variants = [("clean", clean[sample_start:sample_end], plan["words"]),
                                ("poor_audio", far[sample_start:sample_end], plan["words"])]
                    # A chunk where one person says most of the words is also written with no sound.
                    if plan["solo"]:
                        variants.append(("no_audio", None, [word for word in plan["words"] if word["speaker"] == plan["speaker"]]))
                    # Open a writer and write the references for this sound condition.
                    for folder, audio, reference in variants:
                        output = args.out / folder
                        output.mkdir(parents=True, exist_ok=True)
                        clip_writers.append(ClipWriter(output / f"{plan['name']}.mp4", video_stream.codec_context.width,
                                                       video_stream.codec_context.height, fps, audio, sample_rate))
                        (output / f"{plan['name']}.txt").write_text(" ".join(word["word"] for word in reference) + "\n")
                        (output / f"{plan['name']}.ref_words.json").write_text(json.dumps(
                            [{"word": word["word"], "start": round(word["start"] - plan["start"], 3),
                              "end": round(word["end"] - plan["start"], 3), "speaker": word["speaker"]} for word in reference],
                            indent=1) + "\n")
                    writers.append((plan["start"], plan["end"], clip_writers))
                last_end = max(end for _, end, _ in writers)
                # Send each frame to the clips whose time range contains it.
                for frame in video_in.decode(video_stream):
                    seconds = float(frame.time)
                    # Stop once the last clip on this camera has ended.
                    if seconds > last_end:
                        break
                    # Send this frame to each clip whose time range contains it.
                    for start, end, clip_writers in writers:
                        if start <= seconds < end:
                            # Add this frame to each writer of the clip.
                            for writer in clip_writers:
                                writer.add(frame)
                # Close every clip written from this camera.
                for _, _, clip_writers in writers:
                    # Close each clip written from this camera.
                    for writer in clip_writers:
                        writer.close()
            print(f"{meeting} {camera}: {len(todo)} chunks")
        print(f"{meeting}: {len(plans)} usable chunks of {len(chunks)}, "
              f"{sum(plan['solo'] for plan in plans)} also as no_audio")


if __name__ == "__main__":
    main()
