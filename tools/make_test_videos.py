#!/usr/bin/env python3
"""Wrap a few labelled test clips in real video containers, to check that
ClearWhisper handles video files and not just audio.

Makes, from data/synthetic/clean/s000.wav etc.:
  <out>/h264_aac.mp4       common phone/web format
  <out>/pcm.mov            uncompressed audio in a QuickTime file
  <out>/aac_44k_stereo.mkv different sample rate and two channels
  <out>/no_audio.mp4       picture only (ClearWhisper should stop with exit code 2)
Each with a matching .txt reference. The picture is a plain coloured frame.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from faster_whisper.audio import decode_audio

FPS = 25


def pick_video_codec() -> str:
    for name in ("libx264", "h264_videotoolbox", "mpeg4"):
        try:
            av.codec.Codec(name, "w")
            return name
        except Exception:
            continue
    raise SystemExit("no usable video encoder in this PyAV build")


def write_video(path: Path, audio: np.ndarray | None, sr: int, channels: int, acodec: str | None, seconds: float):
    vcodec = pick_video_codec()
    with av.open(str(path), "w") as out:
        v = out.add_stream(vcodec, rate=FPS)
        v.width, v.height, v.pix_fmt = 320, 240, "yuv420p"
        a = None
        if audio is not None:
            a = out.add_stream(acodec, rate=sr)
            a.layout = "stereo" if channels == 2 else "mono"

        n_frames = int(seconds * FPS)
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        for i in range(n_frames):
            img[:] = (40, 90 + (i % 50), 160)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = i
            for pkt in v.encode(frame):
                out.mux(pkt)
        for pkt in v.encode():
            out.mux(pkt)

        if a is not None:
            fmt = a.codec_context.codec.audio_formats[0].name
            step = a.codec_context.frame_size or 1024
            data = np.tile(audio, (channels, 1)).astype(np.float32)
            for start in range(0, data.shape[1], step):
                chunk = data[:, start:start + step]
                if fmt.endswith("p"):  # planar: one row per channel
                    arr, f = np.ascontiguousarray(chunk), fmt
                else:  # packed: interleaved in one row
                    arr, f = chunk.T.reshape(1, -1), fmt
                if f.startswith("s16"):
                    arr = (np.clip(arr, -1, 1) * 32767).astype(np.int16)
                af = av.AudioFrame.from_ndarray(arr, format=f, layout=a.layout.name)
                af.sample_rate = sr
                af.pts = start
                af.time_base = Fraction(1, sr)
                for pkt in a.encode(af):
                    out.mux(pkt)
            for pkt in a.encode():
                out.mux(pkt)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    n = int(len(x) * sr_out / sr_in)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=Path("data/synthetic/clean"))
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print("video encoder:", pick_video_codec())

    jobs = [("h264_aac.mp4", "s000", 48000, 1, "aac"),
            ("pcm.mov", "s001", 16000, 1, "pcm_s16le"),
            ("aac_44k_stereo.mkv", "s002", 44100, 2, "aac"),
            ("no_audio.mp4", "s003", None, 1, None)]
    for name, sid, sr, ch, acodec in jobs:
        audio16 = decode_audio(str(args.src / f"{sid}.wav"), sampling_rate=16000)
        seconds = len(audio16) / 16000
        audio = resample(audio16, 16000, sr) if sr else None
        write_video(args.out / name, audio, sr or 16000, ch, acodec, seconds)
        (args.out / name).with_suffix(".txt").write_text((args.src / f"{sid}.txt").read_text())
        print("wrote", args.out / name)


if __name__ == "__main__":
    main()
