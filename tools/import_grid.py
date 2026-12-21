#!/usr/bin/env python3
"""Import clips from the GRID audiovisual corpus (Cooke et al. 2006).

GRID: front-facing talkers saying fixed-pattern sentences ("bin blue at f two now"),
with word timings. Good for checking word timing and, later, lip reading.
Not realistic speech (tiny vocabulary), so keep it out of data/real/.

Source: https://spandh.dcs.shef.ac.uk/gridcorpus/ ("freely available for research use").

Reads  data/raw/grid/<talker>/video.zip and align.tar
Writes data/grid/<talker>/<id>.mpg           original video (with sound)
       data/grid/<talker>/<id>.txt           reference transcript
       data/grid/<talker>/<id>.ref_words.json reference word timings (seconds)
"""
from __future__ import annotations

import argparse
import json
import random
import tarfile
import zipfile
from pathlib import Path

ALIGN_RATE = 25000  # GRID .align times are in 1/25000 s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw/grid"))
    ap.add_argument("--out", type=Path, default=Path("data/grid"))
    ap.add_argument("--per-talker", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for talker_dir in sorted(p for p in args.raw.iterdir() if p.is_dir()):
        talker = talker_dir.name
        aligns = {}
        with tarfile.open(talker_dir / "align.tar") as tf:
            for m in tf.getmembers():
                if m.name.endswith(".align"):
                    rows = [line.split() for line in tf.extractfile(m).read().decode().splitlines() if line.strip()]
                    words = [{"word": w, "start": int(a) / ALIGN_RATE, "end": int(b) / ALIGN_RATE}
                             for a, b, w in rows if w not in ("sil", "sp")]
                    aligns[Path(m.name).stem] = words

        out = args.out / talker
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(talker_dir / "video.zip") as zf:
            videos = {Path(n).stem: n for n in zf.namelist() if n.endswith(".mpg")}
            ids = sorted(set(videos) & set(aligns))
            random.Random(args.seed).shuffle(ids)
            for cid in ids[: args.per_talker]:
                (out / f"{cid}.mpg").write_bytes(zf.read(videos[cid]))
                words = aligns[cid]
                (out / f"{cid}.txt").write_text(" ".join(w["word"] for w in words) + "\n")
                (out / f"{cid}.ref_words.json").write_text(json.dumps(words, indent=1) + "\n")
        print(f"{talker}: {min(args.per_talker, len(ids))} clips -> {out}  ({len(ids)} available)")


if __name__ == "__main__":
    main()
