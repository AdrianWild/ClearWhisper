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
    """Return the first video encoder this PyAV build can write."""
    # Try the common encoders in order.
    for name in ("libx264", "h264_videotoolbox", "mpeg4"):
        try:
            av.codec.Codec(name, "w")
            return name
        except Exception:
            continue
    raise SystemExit("no usable video encoder in this PyAV build")


def write_video(path: Path, audio: np.ndarray | None, sample_rate: int, channels: int,
                audio_codec: str | None, seconds: float):
    """Write a short coloured video, with sound when audio is given."""
    video_codec = pick_video_codec()
    with av.open(str(path), "w") as output:
        video_stream = output.add_stream(video_codec, rate=FPS)
        video_stream.width, video_stream.height, video_stream.pix_fmt = 320, 240, "yuv420p"
        audio_stream = None
        # A clip with sound gets an audio stream at the requested rate.
        if audio is not None:
            audio_stream = output.add_stream(audio_codec, rate=sample_rate)
            audio_stream.layout = "stereo" if channels == 2 else "mono"

        frame_count = int(seconds * FPS)
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        # Each frame is a plain colour that shifts a little from frame to frame.
        for frame_index in range(frame_count):
            image[:] = (40, 90 + (frame_index % 50), 160)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = frame_index
            # Mux each packet the encoder produces for this frame.
            for packet in video_stream.encode(frame):
                output.mux(packet)
        # Flush the frames still held by the encoder.
        for packet in video_stream.encode():
            output.mux(packet)

        # Write the sound only when this clip has an audio stream.
        if audio_stream is not None:
            sample_format = audio_stream.codec_context.codec.audio_formats[0].name
            step = audio_stream.codec_context.frame_size or 1024
            data = np.tile(audio, (channels, 1)).astype(np.float32)
            # Encode the sound in chunks of the encoder's frame size.
            for start in range(0, data.shape[1], step):
                chunk = data[:, start:start + step]
                # Planar sound is one row per channel. Packed sound is interleaved.
                if sample_format.endswith("p"):  # planar: one row per channel
                    samples = np.ascontiguousarray(chunk)
                else:  # packed: interleaved in one row
                    samples = chunk.T.reshape(1, -1)
                # 16-bit sound is scaled from the float samples.
                if sample_format.startswith("s16"):
                    samples = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
                audio_frame = av.AudioFrame.from_ndarray(samples, format=sample_format, layout=audio_stream.layout.name)
                audio_frame.sample_rate = sample_rate
                audio_frame.pts = start
                audio_frame.time_base = Fraction(1, sample_rate)
                # Mux each packet the audio encoder produces for this chunk.
                for packet in audio_stream.encode(audio_frame):
                    output.mux(packet)
            # Flush the sound still held by the encoder.
            for packet in audio_stream.encode():
                output.mux(packet)


def resample(samples: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """Return the samples resampled from rate_in to rate_out by linear interpolation."""
    count = int(len(samples) * rate_out / rate_in)
    return np.interp(np.linspace(0, len(samples) - 1, count), np.arange(len(samples)), samples).astype(np.float32)


def main() -> None:
    """Write the four test videos and their reference transcripts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("data/synthetic/clean"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print("video encoder:", pick_video_codec())

    jobs = [("h264_aac.mp4", "s000", 48000, 1, "aac"),
            ("pcm.mov", "s001", 16000, 1, "pcm_s16le"),
            ("aac_44k_stereo.mkv", "s002", 44100, 2, "aac"),
            ("no_audio.mp4", "s003", None, 1, None)]
    # Each job is one container, one source clip, and one sound format.
    for name, clip_id, sample_rate, channels, audio_codec in jobs:
        audio_16k = decode_audio(str(args.src / f"{clip_id}.wav"), sampling_rate=16000)
        seconds = len(audio_16k) / 16000
        audio = resample(audio_16k, 16000, sample_rate) if sample_rate else None
        write_video(args.out / name, audio, sample_rate or 16000, channels, audio_codec, seconds)
        (args.out / name).with_suffix(".txt").write_text((args.src / f"{clip_id}.txt").read_text())
        print("wrote", args.out / name)


if __name__ == "__main__":
    main()
