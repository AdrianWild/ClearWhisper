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
    """Copy a sample of each talker's GRID clips, with their transcripts and word times."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/grid"))
    parser.add_argument("--out", type=Path, default=Path("data/grid"))
    parser.add_argument("--per-talker", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Each talker folder holds one align archive and one video archive.
    for talker_dir in sorted(path for path in args.raw.iterdir() if path.is_dir()):
        talker = talker_dir.name
        aligns = {}
        with tarfile.open(talker_dir / "align.tar") as archive:
            # Each .align file is one clip's word times.
            for member in archive.getmembers():
                if member.name.endswith(".align"):
                    rows = [line.split() for line in archive.extractfile(member).read().decode().splitlines()
                            if line.strip()]
                    words = [{"word": word, "start": int(start) / ALIGN_RATE, "end": int(end) / ALIGN_RATE}
                             for start, end, word in rows if word not in ("sil", "sp")]
                    aligns[Path(member.name).stem] = words

        output = args.out / talker
        output.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(talker_dir / "video.zip") as videos_zip:
            videos = {Path(name).stem: name for name in videos_zip.namelist() if name.endswith(".mpg")}
            clip_ids = sorted(set(videos) & set(aligns))
            random.Random(args.seed).shuffle(clip_ids)
            # Write the chosen clips, their transcripts, and their word times.
            for clip_id in clip_ids[: args.per_talker]:
                (output / f"{clip_id}.mpg").write_bytes(videos_zip.read(videos[clip_id]))
                words = aligns[clip_id]
                (output / f"{clip_id}.txt").write_text(" ".join(word["word"] for word in words) + "\n")
                (output / f"{clip_id}.ref_words.json").write_text(json.dumps(words, indent=1) + "\n")
        print(f"{talker}: {min(args.per_talker, len(clip_ids))} clips -> {output}  ({len(clip_ids)} available)")


if __name__ == "__main__":
    main()
