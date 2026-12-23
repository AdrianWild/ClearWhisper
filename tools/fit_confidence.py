#!/usr/bin/env python3
"""Fit the noise-aware word confidence model (Phase 2) and report how honest it is.

Usage:
  tools/fit_confidence.py data/real data/synthetic data/grid --model small \
      --out models/confidence_small.json --report docs/checks/confidence_model_small.txt

For each labelled clip (media + .txt), recognises it, computes per-word features
(cwlib/confidence.py) and marks each word right/wrong against the reference.
Clips are split into fit/test halves by name. Compares on the held-out half:
  raw        the model's own word probability
  platt      one global correction curve on the raw probability
  features   the noise-aware model (what clearwhisper.py uses)
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cwlib.asr import has_audio_stream, load_audio, load_model, transcribe  # noqa: E402
from cwlib.confidence import FEATURES, ConfidenceModel, word_features  # noqa: E402
from tools.eval_confidence import MEDIA, align_correct, ece, fit_platt  # noqa: E402


def collect(data: Path, model_name: str, language: str, get_model) -> list[dict]:
    cache = data / f".features_cache_{model_name}.jsonl"
    cached = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            cached[(r["path"], r["ref"], tuple(r["features"]))] = r
    clips = sorted(f for f in data.rglob("*") if f.suffix.lower() in MEDIA and f.with_suffix(".txt").exists())
    clips = [c for c in clips if has_audio_stream(c)]
    recs = []
    for k, clip in enumerate(clips, 1):
        ref = clip.with_suffix(".txt").read_text()
        rel = str(clip.relative_to(data))
        key = (rel, ref, tuple(FEATURES))
        if key in cached:
            recs.append(cached[key])
            continue
        audio = load_audio(clip)
        segs, _ = transcribe(get_model(), audio, language)
        words = [w for s in segs for w in s["words"]]
        feats = word_features(segs, audio)
        flags, errs, n_ref = align_correct([w["word"] for w in words], ref)
        cond = f"{data.name}/{clip.parent.relative_to(data)}" if clip.parent != data else data.name
        recs.append({"path": rel, "ref": ref, "features": FEATURES, "clip": clip.stem, "condition": cond,
                     "errors": errs, "ref_words": n_ref,
                     "words": [{"word": w["word"], "p": w["probability"], "x": x, "correct": f}
                               for w, x, f in zip(words, feats, flags) if f is not None]})
        print(f"[{k}/{len(clips)}] {cond}/{clip.stem}: {errs}/{n_ref} errors", file=sys.stderr)
        if k % 10 == 0:  # save progress
            cache.write_text("".join(json.dumps(r) + "\n" for r in recs))
    cache.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return recs


def is_fit(rec: dict) -> bool:
    return zlib.crc32(rec["clip"].encode()) % 2 == 0


def arrays(recs):
    X = np.array([w["x"] for r in recs for w in r["words"]], dtype=float).reshape(-1, len(FEATURES))
    p = np.array([w["p"] for r in recs for w in r["words"]], dtype=float)
    y = np.array([w["correct"] for r in recs for w in r["words"]], dtype=float)
    return X, p, y


def logloss(q, y):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, nargs="+")
    ap.add_argument("--model", default="small")
    ap.add_argument("--language", default="en")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    holder = {}

    def get_model():
        if "m" not in holder:
            holder["m"] = load_model(args.model)
        return holder["m"]

    recs = [r for d in args.data for r in collect(d, args.model, args.language, get_model)]
    fit = [r for r in recs if is_fit(r)]
    test = [r for r in recs if not is_fit(r)]
    Xf, pf, yf = arrays(fit)

    a, b = fit_platt(pf, yf)
    model = ConfidenceModel.fit(Xf, yf, meta={"whisper_model": args.model, "fit_words": int(len(yf)),
                                              "data": [str(d) for d in args.data]})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.out)

    def platt(p):
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        return 1 / (1 + np.exp(-(a * np.log(pc / (1 - pc)) + b)))

    lines = [f"whisper model: {args.model}   fit words: {len(yf)}   test words: {len(arrays(test)[2])}",
             f"saved: {args.out}" if args.out else "", "",
             "Held-out clips. ECE = average gap between stated and actual % right (0 = honest).",
             f"  {'condition':<26}{'words':>6}{'right':>7}{'raw':>7}{'platt':>7}{'model':>7}"
             f"{'ECE raw':>9}{'ECE platt':>10}{'ECE model':>10}"]
    by = defaultdict(list)
    for r in test:
        by[r["condition"]].append(r)
    by["ALL"] = test
    for cond in sorted(by, key=lambda c: (c == "ALL", c)):
        X, p, y = arrays(by[cond])
        if len(y) == 0:
            continue
        qp, qm = platt(p), model.predict(X)
        lines.append(f"  {cond:<26}{len(y):6d}{y.mean():7.1%}{p.mean():7.1%}{qp.mean():7.1%}{qm.mean():7.1%}"
                     f"{ece(p, y):9.3f}{ece(qp, y):10.3f}{ece(qm, y):10.3f}")
    X, p, y = arrays(test)
    lines += ["", f"log-loss (lower is better): raw {logloss(p, y):.3f}  platt {logloss(platt(p), y):.3f}  "
                  f"model {logloss(model.predict(X), y):.3f}", "",
              "Model weights (standardised features; positive = more likely right):"]
    lines += [f"  {n:<18}{c:+.3f}" for n, c in sorted(zip(FEATURES, model.coef), key=lambda t: -abs(t[1]))]
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
