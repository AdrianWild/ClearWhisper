#!/usr/bin/env python3
"""Make GRID videos with bad sound but clear lips (Phase 6 test material).

Mixes babble (several TTS voices talking at once, as in
make_synthetic_testset.py) into the audio of data/grid clips at the given SNRs,
keeping the original video. Writes data/grid_noisy/<snr>/<id>.mp4 plus .txt and
.ref_words.json copied from the source clip.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.asr import load_audio  # noqa: E402
from tools.import_ami import ClipWriter  # noqa: E402
from tools.make_synthetic_testset import BABBLE_VOICES, SENTENCES, tts  # noqa: E402

SAMPLE_RATE = 16000


def main() -> None:
    """Write GRID clips whose sound has babble mixed in at each requested level."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, nargs="+", default=[Path("data/grid/s1"), Path("data/grid/s4")])
    parser.add_argument("--out", type=Path, default=Path("data/grid_noisy"))
    parser.add_argument("--snrs", default="0,-5")
    parser.add_argument("--per-talker", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    with tempfile.TemporaryDirectory() as temporary:
        tracks = [np.concatenate([tts(sentence, voice, Path(temporary)) for sentence in SENTENCES[:15]])
                  for voice in BABBLE_VOICES]

    # Each source folder is one talker.
    for source in args.src:
        clips = sorted(source.glob("*.mpg"))[: args.per_talker]
        # Mix babble into each clip, then write one file per noise level.
        for clip in clips:
            clean = load_audio(clip)
            clean_power = np.mean(clean ** 2) + 1e-12
            babble = np.zeros_like(clean)
            # Four talker tracks, each cut at a random start, make the babble.
            for track_index in rng.choice(len(tracks), 4, replace=False):
                start = rng.integers(0, len(tracks[track_index]) - len(clean))
                babble += tracks[track_index][start:start + len(clean)]
            # Each requested level gets its own mixed file.
            for snr in [float(value) for value in args.snrs.split(",")]:
                scale = np.sqrt(clean_power / ((np.mean(babble ** 2) + 1e-12) * 10 ** (snr / 10)))
                mix = clean + scale * babble
                mix = (0.9 * mix / (np.abs(mix).max() + 1e-9)).astype(np.float32)
                output = args.out / f"babble_{snr:+.0f}dB"
                output.mkdir(parents=True, exist_ok=True)
                name = f"{source.name}_{clip.stem}"
                with av.open(str(clip)) as video_in:
                    video_stream = video_in.streams.video[0]
                    writer = ClipWriter(output / f"{name}.mp4", video_stream.codec_context.width,
                                        video_stream.codec_context.height,
                                        video_stream.average_rate or Fraction(25), mix, SAMPLE_RATE)
                    # Copy each picture frame, with the mixed sound written by the clip writer.
                    for frame in video_in.decode(video_stream):
                        writer.add(frame)
                    writer.close()
                # The transcript and the word times stay the same as the clean clip.
                for extension in (".txt", ".ref_words.json"):
                    shutil.copy(clip.with_suffix(extension), output / f"{name}{extension}")
            print(clip)


if __name__ == "__main__":
    main()
