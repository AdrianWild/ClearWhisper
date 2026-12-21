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

SR = 16000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, nargs="+", default=[Path("data/grid/s1"), Path("data/grid/s4")])
    ap.add_argument("--out", type=Path, default=Path("data/grid_noisy"))
    ap.add_argument("--snrs", default="0,-5")
    ap.add_argument("--per-talker", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    with tempfile.TemporaryDirectory() as td:
        tracks = [np.concatenate([tts(s, v, Path(td)) for s in SENTENCES[:15]]) for v in BABBLE_VOICES]

    for src in args.src:
        clips = sorted(src.glob("*.mpg"))[: args.per_talker]
        for clip in clips:
            clean = load_audio(clip)
            p_clean = np.mean(clean ** 2) + 1e-12
            babble = np.zeros_like(clean)
            for t in rng.choice(len(tracks), 4, replace=False):
                s = rng.integers(0, len(tracks[t]) - len(clean))
                babble += tracks[t][s:s + len(clean)]
            for snr in [float(x) for x in args.snrs.split(",")]:
                scale = np.sqrt(p_clean / ((np.mean(babble ** 2) + 1e-12) * 10 ** (snr / 10)))
                mix = clean + scale * babble
                mix = (0.9 * mix / (np.abs(mix).max() + 1e-9)).astype(np.float32)
                d = args.out / f"babble_{snr:+.0f}dB"
                d.mkdir(parents=True, exist_ok=True)
                name = f"{src.name}_{clip.stem}"
                with av.open(str(clip)) as vin:
                    vs = vin.streams.video[0]
                    w = ClipWriter(d / f"{name}.mp4", vs.codec_context.width, vs.codec_context.height,
                                   vs.average_rate or Fraction(25), mix, SR)
                    for frame in vin.decode(vs):
                        w.add(frame)
                    w.close()
                for ext in (".txt", ".ref_words.json"):
                    shutil.copy(clip.with_suffix(ext), d / f"{name}{ext}")
            print(clip)


if __name__ == "__main__":
    main()
