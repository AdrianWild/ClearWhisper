#!/usr/bin/env python3
"""Cut hand-picked test candidates from an AMI meeting: one chosen camera, three
sound conditions.

Unlike import_ami.py (which films whoever talks most in each minute), this follows
one camera you choose, so you can build sets by what the speaker looks like or by
how many people are in the shot:

    tools/make_candidates.py IS1006a --camera Closeup3 --label male_mustache
    tools/make_candidates.py IS1006a --camera R --label conference_two_people

Writes, under data/candidates/<label>/:
  clean/<meeting>_<camera>_<n>.mp4       close-talking mics mixed (Mix-Headset)
  poor_audio/...                         same picture, distant room mic (Array1-01)
  no_audio/...                           picture only
each with <clip>.txt (reference transcript) and <clip>.ref_words.json (word times
relative to the clip, with the speaker letter).

Close-up camera: the --count one-minute stretches where that camera's person says
the most. clean/poor_audio references hold everyone's words (they are all audible);
the no_audio reference holds only the on-camera person's words.
Wide camera (L, R, C, Corner, Overview1...): the stretches with the most talk. The
corpus doesn't record who is visible on a wide camera, so every reference holds
everyone's words: for no_audio, compare a face's lip-read words against the words of
the speaker letter that matches it.

Needs data/raw/ami/<meeting>/<meeting>.<camera>.avi, .Mix-Headset.wav, .Array1-01.wav
and the AMI manual annotations (see docs/FOOTAGE.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.import_ami import ClipWriter, load_words, make_chunks, read_wav, speaker_cameras  # noqa: E402


def main() -> None:
    """Write the chosen camera's busiest stretches as clean, poor-sound, and picture-only clips."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("meeting")
    parser.add_argument("--camera", required=True, help="Closeup1..4, or a wide camera (L, R, C, Corner, Overview1, ...)")
    parser.add_argument("--label", required=True, help="folder name for this set, e.g. male_mustache")
    parser.add_argument("--count", type=int, default=4, help="how many clips (default 4)")
    parser.add_argument("--chunk", type=float, default=60.0, help="target clip length, seconds")
    parser.add_argument("--min-words", type=int, default=25)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/ami")
    parser.add_argument("--ann", type=Path, default=ROOT / "data/raw/ami/annotations/manual")
    parser.add_argument("--out", type=Path, default=ROOT / "data/candidates")
    args = parser.parse_args()

    meeting, camera, source = args.meeting, args.camera, args.raw / args.meeting
    words = load_words(args.ann, meeting)
    on_camera = next((speaker for speaker, speaker_camera in speaker_cameras(args.ann, meeting).items()
                      if speaker_camera == camera), None)  # None: wide shot
    clean, sample_rate = read_wav(source / f"{meeting}.Mix-Headset.wav")
    far, far_rate = read_wav(source / f"{meeting}.Array1-01.wav")
    assert sample_rate == far_rate, "sample rates differ"

    plans = []
    # Keep the stretches where the on-camera person, or everyone on a wide shot, says enough words.
    for index, (start, end) in enumerate(make_chunks(words, args.chunk, 0.4)):
        chunk_words = [word for word in words if word["start"] >= start and word["end"] <= end and not word["filler"]]
        own_words = [word for word in chunk_words if word["speaker"] == on_camera] if on_camera else chunk_words
        if len(own_words) >= args.min_words:
            plans.append({"name": f"{meeting}_{camera}_{index:02d}", "start": start, "end": end,
                          "all": chunk_words, "own": own_words})
    plans = sorted(sorted(plans, key=lambda plan: -len(plan["own"]))[:args.count], key=lambda plan: plan["start"])
    # No stretch with enough words means this camera cannot make the requested clips.
    if not plans:
        raise SystemExit(f"no stretch of {meeting} has {args.min_words}+ words for camera {camera}")

    with av.open(str(source / f"{meeting}.{camera}.avi")) as video_in:
        video_stream = video_in.streams.video[0]
        fps = video_stream.average_rate or Fraction(25)
        jobs = []
        # Open a writer and write the references for each chosen stretch.
        for plan in plans:
            sample_start, sample_end = int(plan["start"] * sample_rate), int(plan["end"] * sample_rate)
            clip_writers = []
            # Open a writer and write the references for this sound condition.
            for folder, audio, reference in (("clean", clean[sample_start:sample_end], plan["all"]),
                                             ("poor_audio", far[sample_start:sample_end], plan["all"]),
                                             ("no_audio", None, plan["own"])):
                output = args.out / args.label / folder
                output.mkdir(parents=True, exist_ok=True)
                clip_writers.append(ClipWriter(output / f"{plan['name']}.mp4", video_stream.codec_context.width,
                                               video_stream.codec_context.height, fps, audio, sample_rate))
                (output / f"{plan['name']}.txt").write_text(" ".join(word["word"] for word in reference) + "\n")
                (output / f"{plan['name']}.ref_words.json").write_text(json.dumps(
                    [{"word": word["word"], "start": round(word["start"] - plan["start"], 3),
                      "end": round(word["end"] - plan["start"], 3),
                      "speaker": word["speaker"]} for word in reference], indent=1) + "\n")
            jobs.append((plan["start"], plan["end"], clip_writers))
        last_end = max(end for _, end, _ in jobs)
        # Send each frame to the clips whose time range contains it.
        for frame in video_in.decode(video_stream):
            seconds = float(frame.time)
            # Stop once the last chosen clip has ended.
            if seconds > last_end:
                break
            # Send this frame to each clip whose time range contains it.
            for start, end, clip_writers in jobs:
                if start <= seconds < end:
                    # Add this frame to each writer of the clip.
                    for writer in clip_writers:
                        writer.add(frame)
        # Close every clip written from this camera.
        for _, _, clip_writers in jobs:
            # Close each clip written from this camera.
            for writer in clip_writers:
                writer.close()
    who = f"speaker {on_camera}" if on_camera else "wide shot"
    print(f"{args.label}: {len(plans)} clips x 3 sound conditions from {meeting} {camera} ({who}); "
          f"words by the on-camera person per clip: {[len(plan['own']) for plan in plans]}")


if __name__ == "__main__":
    main()
