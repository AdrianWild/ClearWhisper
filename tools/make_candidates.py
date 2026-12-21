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
and the AMI manual annotations (see docs/DATA_SOURCES.md).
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meeting")
    ap.add_argument("--camera", required=True, help="Closeup1..4, or a wide camera (L, R, C, Corner, Overview1, ...)")
    ap.add_argument("--label", required=True, help="folder name for this set, e.g. male_mustache")
    ap.add_argument("--count", type=int, default=4, help="how many clips (default 4)")
    ap.add_argument("--chunk", type=float, default=60.0, help="target clip length, seconds")
    ap.add_argument("--min-words", type=int, default=25)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/ami")
    ap.add_argument("--ann", type=Path, default=ROOT / "data/raw/ami/annotations/manual")
    ap.add_argument("--out", type=Path, default=ROOT / "data/candidates")
    args = ap.parse_args()

    m, cam, src = args.meeting, args.camera, args.raw / args.meeting
    words = load_words(args.ann, m)
    on_camera = next((spk for spk, c in speaker_cameras(args.ann, m).items() if c == cam), None)  # None: wide shot
    clean, sr = read_wav(src / f"{m}.Mix-Headset.wav")
    far, sr2 = read_wav(src / f"{m}.Array1-01.wav")
    assert sr == sr2, "sample rates differ"

    plans = []
    for idx, (t0, t1) in enumerate(make_chunks(words, args.chunk, 0.4)):
        cw = [w for w in words if w["start"] >= t0 and w["end"] <= t1 and not w["filler"]]
        mine = [w for w in cw if w["spk"] == on_camera] if on_camera else cw
        if len(mine) >= args.min_words:
            plans.append({"name": f"{m}_{cam}_{idx:02d}", "t0": t0, "t1": t1, "all": cw, "mine": mine})
    plans = sorted(sorted(plans, key=lambda p: -len(p["mine"]))[:args.count], key=lambda p: p["t0"])
    if not plans:
        raise SystemExit(f"no stretch of {m} has {args.min_words}+ words for camera {cam}")

    with av.open(str(src / f"{m}.{cam}.avi")) as vin:
        vs = vin.streams.video[0]
        fps = vs.average_rate or Fraction(25)
        jobs = []
        for p in plans:
            a0, a1 = int(p["t0"] * sr), int(p["t1"] * sr)
            ws = []
            for folder, audio, ref in (("clean", clean[a0:a1], p["all"]), ("poor_audio", far[a0:a1], p["all"]),
                                       ("no_audio", None, p["mine"])):
                d = args.out / args.label / folder
                d.mkdir(parents=True, exist_ok=True)
                ws.append(ClipWriter(d / f"{p['name']}.mp4", vs.codec_context.width, vs.codec_context.height,
                                     fps, audio, sr))
                (d / f"{p['name']}.txt").write_text(" ".join(w["word"] for w in ref) + "\n")
                (d / f"{p['name']}.ref_words.json").write_text(json.dumps(
                    [{"word": w["word"], "start": round(w["start"] - p["t0"], 3), "end": round(w["end"] - p["t0"], 3),
                      "speaker": w["spk"]} for w in ref], indent=1) + "\n")
            jobs.append((p["t0"], p["t1"], ws))
        last_end = max(t1 for _, t1, _ in jobs)
        for frame in vin.decode(vs):
            t = float(frame.time)
            if t > last_end:
                break
            for t0, t1, ws in jobs:
                if t0 <= t < t1:
                    for w in ws:
                        w.add(frame)
        for _, _, ws in jobs:
            for w in ws:
                w.close()
    who = f"speaker {on_camera}" if on_camera else "wide shot"
    print(f"{args.label}: {len(plans)} clips x 3 sound conditions from {m} {cam} ({who}); "
          f"words by the on-camera person per clip: {[len(p['mine']) for p in plans]}")


if __name__ == "__main__":
    main()
