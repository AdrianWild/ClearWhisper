#!/usr/bin/env python3
"""Check how well ClearWhisper's word confidence matches reality, and fit a calibration.

Input: a folder of labelled clips. Any media file (video or audio) with a sibling
.txt holding the correct transcript, e.g.  data/real/interview1.mp4 + interview1.txt.
Sub-folders are reported separately as "conditions" (e.g. clean/, babble_-5dB/).

For every recognised word we record its raw confidence and whether it was right
(aligned to the reference by minimum edit distance). Then:
  * reliability table: in each confidence band, how often words were actually right
  * ECE (expected calibration error): average gap between stated confidence and
    actual accuracy, weighted by words per band. 0 = perfectly honest.
  * fit Platt scaling (sigmoid(a*logit(p)+b)) on half the clips, test on the other
    half, write calibration.json for `clearwhisper.py --calibration`.

Clips are split into fit/test halves by file name, so the same sentence under
different noise conditions always lands in the same half.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clearwhisper import apply_calibration, has_audio_stream, load_model, transcribe_words  # noqa: E402

MEDIA = {".wav", ".mp3", ".m4a", ".aiff", ".flac", ".ogg", ".mp4", ".mov", ".mkv", ".webm", ".avi", ".mpg", ".m4v"}


DIGITS = "zero one two three four five six seven eight nine".split()


def norm_tokens(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    text = re.sub(r"(?<=[a-z])(?=[0-9])|(?<=[0-9])(?=[a-z])", " ", text)  # "f2" -> "f 2"
    toks = [t.strip("'") for t in text.split() if t.strip("'")]
    # Single digits to words, so "F2" matches a reference "f two". Longer numbers are left alone.
    return [DIGITS[int(t)] if len(t) == 1 and t.isdigit() else t for t in toks]


def align_correct(hyp_words: list[str], ref_text: str) -> tuple[list[bool], int, int]:
    """Return (correct flag per hyp word, edit errors, reference length)."""
    ref = norm_tokens(ref_text)
    hyp, owner = [], []
    for i, w in enumerate(hyp_words):
        for t in norm_tokens(w):
            hyp.append(t)
            owner.append(i)
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    tok_ok = [False] * m
    i, j = n, m
    while i > 0 and j > 0:
        if d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            tok_ok[j - 1] = ref[i - 1] == hyp[j - 1]
            i, j = i - 1, j - 1
        elif d[i, j] == d[i, j - 1] + 1:
            j -= 1
        else:
            i -= 1
    ok = [True] * len(hyp_words)
    has_tok = [False] * len(hyp_words)
    for t, o in enumerate(owner):
        has_tok[o] = True
        ok[o] = ok[o] and tok_ok[t]
    # A hyp "word" that is pure punctuation has no tokens: drop it from scoring by marking None later.
    return [ok[k] if has_tok[k] else None for k in range(len(hyp_words))], int(d[n, m]), n


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    if len(p) == 0:
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return total / len(p)


def fit_platt(p: np.ndarray, y: np.ndarray, iters: int = 100, l2: float = 1e-3) -> tuple[float, float]:
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.log(pc / (1 - pc))
    w = np.array([1.0, 0.0])  # start at identity
    X = np.stack([x, np.ones_like(x)], axis=1)
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (q - y) + l2 * w
        H = (X * (q * (1 - q))[:, None]).T @ X + l2 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0]), float(w[1])


def reliability_rows(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[str]:
    rows = []
    idx = np.minimum((p * bins).astype(int), bins - 1)
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append(f"  {b * 100 // bins:3d}-{(b + 1) * 100 // bins:3d}%  {m.sum():5d} words  "
                        f"stated {p[m].mean():6.1%}  actually right {y[m].mean():6.1%}")
    return rows


def collect(data: Path, model_name: str, language: str | None, cache: Path) -> list[dict]:
    """Recognise every labelled clip. Results are cached per clip (keyed by model, clip
    path and reference text), so adding clips or fixing a transcript only re-runs those clips."""
    clips = sorted(f for f in data.rglob("*") if f.suffix.lower() in MEDIA and f.with_suffix(".txt").exists())
    silent = [c for c in clips if not has_audio_stream(c)]
    if silent:
        print(f"skipping {len(silent)} clips with no audio track (for the lip-reading phase)", file=sys.stderr)
        clips = [c for c in clips if c not in silent]
    if not clips:
        sys.exit(f"no media files with matching .txt references under {data}")

    cached = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            cached[(r.get("model"), r.get("path"), r.get("ref"))] = r

    model = None
    recs = []
    for k, clip in enumerate(clips, 1):
        ref = clip.with_suffix(".txt").read_text()
        rel = str(clip.relative_to(data))
        key = (model_name, rel, ref)
        if key in cached:
            recs.append(cached[key])
            continue
        model = model or load_model(model_name)
        segs, _ = transcribe_words(model, clip, language)
        words = [w for s in segs for w in s["words"]]
        flags, errs, n_ref = align_correct([w["word"] for w in words], ref)
        cond = str(clip.parent.relative_to(data)) if clip.parent != data else "."
        recs.append({"model": model_name, "path": rel, "ref": ref, "clip": clip.stem, "condition": cond,
                     "errors": errs, "ref_words": n_ref,
                     "words": [{"word": w["word"], "p": w["probability"], "correct": f}
                               for w, f in zip(words, flags) if f is not None]})
        print(f"[{k}/{len(clips)}] {cond}/{clip.stem}: {errs}/{n_ref} errors", file=sys.stderr)
    n_new = sum(1 for r in recs if (r["model"], r["path"], r["ref"]) not in cached)
    print(f"{len(recs) - n_new} clips from cache, {n_new} newly recognised", file=sys.stderr)
    cache.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="folder of media files with sibling .txt references")
    ap.add_argument("--model", default="small")
    ap.add_argument("--language", default="en")
    ap.add_argument("--out", type=Path, default=Path("calibration.json"))
    ap.add_argument("--report", type=Path, default=None, help="also write the report to this file")
    args = ap.parse_args()

    recs = collect(args.data, args.model, args.language, args.data / f".eval_cache_{args.model}.jsonl")

    def is_fit(clip: str) -> bool:
        return zlib.crc32(clip.encode()) % 2 == 0

    def arrays(rs):
        p = np.array([w["p"] for r in rs for w in r["words"]], dtype=float)
        y = np.array([w["correct"] for r in rs for w in r["words"]], dtype=float)
        return p, y

    fit_p, fit_y = arrays([r for r in recs if is_fit(r["clip"])])
    a, b = fit_platt(fit_p, fit_y)
    cal = {"model": args.model, "method": "platt_logit", "a": a, "b": b,
           "fitted_on": str(args.data), "fit_words": int(len(fit_p))}
    args.out.write_text(json.dumps(cal, indent=2) + "\n")

    lines = [f"model: {args.model}   data: {args.data}",
             f"calibration fitted on {len(fit_p)} words: a={a:.3f} b={b:.3f}  -> {args.out}", ""]
    by_cond = defaultdict(list)
    for r in recs:
        by_cond[r["condition"]].append(r)
    by_cond["ALL"] = recs

    lines.append("Held-out half (not used for fitting):")
    lines.append(f"  {'condition':<16}{'WER':>7}{'words':>7}{'right':>8}{'stated':>8}{'ECE raw':>9}{'ECE cal':>9}")
    for cond in sorted(by_cond, key=lambda c: (c == "ALL", c)):
        rs = [r for r in by_cond[cond] if not is_fit(r["clip"])]
        p, y = arrays(rs)
        if len(p) == 0:
            continue
        wer = sum(r["errors"] for r in rs) / max(1, sum(r["ref_words"] for r in rs))
        pc = np.array([apply_calibration(v, cal) for v in p])
        lines.append(f"  {cond:<16}{wer:7.1%}{len(p):7d}{y.mean():8.1%}{p.mean():8.1%}"
                     f"{ece(p, y):9.3f}{ece(pc, y):9.3f}")

    p, y = arrays([r for r in recs if not is_fit(r["clip"])])
    pc = np.array([apply_calibration(v, cal) for v in p])
    lines += ["", "Reliability, held-out, raw confidence:"] + reliability_rows(p, y)
    lines += ["", "Reliability, held-out, calibrated confidence:"] + reliability_rows(pc, y)

    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
