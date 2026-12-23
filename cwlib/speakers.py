"""Who spoke each word (Phase 7).

Audio: split the transcript into short stretches at pauses (or at most MAX_STRETCH
seconds), compute a voiceprint for each with SpeechBrain's ECAPA speaker model
(speechbrain/spkrec-ecapa-voxceleb, Apache-2.0, no account needed), and group
similar voiceprints (agglomerative clustering, cosine distance). Each group is a
speaker: S1, S2, ...

Faces: a speaker group is linked to the face track that Light-ASD scores as
speaking while that group talks (cwlib/light_asd), if the link is clear.
When the Light-ASD weights are missing, the link falls back to mouth-opening
spread (cwlib/face.speaking_score).

pyannote (the usual tool) was not used because its models need a Hugging Face
account that has accepted their terms.
"""
from __future__ import annotations

import numpy as np

from .asr import SR

PAUSE = 0.3          # split at gaps between words longer than this (s)
MAX_STRETCH = 4.0    # and keep stretches at most this long (s)
MIN_STRETCH = 0.6    # shorter stretches take the label of their nearest neighbour
DIST_THRESHOLD = 0.8   # cosine distance threshold for merging groups (tuned on AMI, docs/checks/speakers_check.txt)

_enc = None


def _encoder():
    global _enc
    if _enc is None:
        from speechbrain.inference.speaker import EncoderClassifier

        _enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                              savedir="models/hf/spkrec-ecapa-voxceleb",
                                              run_opts={"device": "cpu"})
    return _enc


def stretches(words: list[dict]) -> list[list[int]]:
    """Group word indices into stretches split at pauses / max length."""
    out, cur = [], []
    for i, w in enumerate(words):
        if cur:
            prev = words[cur[-1]]
            if w["start"] - prev["end"] > PAUSE or w["end"] - words[cur[0]]["start"] > MAX_STRETCH:
                out.append(cur)
                cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def embed(audio: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    import torch

    enc = _encoder()
    vecs = []
    for s, e in spans:
        a, b = int(s * SR), int(e * SR)
        seg = audio[a:b]
        if len(seg) < int(0.3 * SR):
            pad = int(0.3 * SR) - len(seg)
            seg = audio[max(0, a - pad // 2): b + pad - pad // 2]
        with torch.inference_mode():
            v = enc.encode_batch(torch.from_numpy(np.ascontiguousarray(seg)).float()[None])[0, 0].cpu().numpy()
        vecs.append(v / (np.linalg.norm(v) + 1e-9))
    return np.array(vecs)


def cluster(vecs: np.ndarray, weights: np.ndarray, threshold: float = DIST_THRESHOLD) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering

    if len(vecs) == 1:
        return np.zeros(1, dtype=int)
    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold, metric="cosine",
                                     linkage="average").fit_predict(vecs)
    # order labels by total speaking time, so S1 is the main speaker
    order = sorted(set(labels), key=lambda l: -weights[labels == l].sum())
    remap = {l: k for k, l in enumerate(order)}
    return np.array([remap[l] for l in labels])


def label_words(audio: np.ndarray, words: list[dict], threshold: float = DIST_THRESHOLD) -> list[str | None]:
    """Speaker label ('S1', 'S2', ...) per word."""
    if not words:
        return []
    st = stretches(words)
    spans = [(words[s[0]]["start"], words[s[-1]]["end"]) for s in st]
    durs = np.array([e - s for s, e in spans])
    long_idx = [k for k, d in enumerate(durs) if d >= MIN_STRETCH] or list(range(len(st)))
    vecs = embed(audio, [spans[k] for k in long_idx])
    labs = cluster(vecs, durs[long_idx], threshold)
    stretch_label = {}
    for k, l in zip(long_idx, labs):
        stretch_label[k] = int(l)
    for k in range(len(st)):  # short stretches: nearest long stretch in time
        if k not in stretch_label:
            mid = sum(spans[k]) / 2
            near = min(long_idx, key=lambda j: abs(sum(spans[j]) / 2 - mid))
            stretch_label[k] = stretch_label[near]
    out: list[str | None] = [None] * len(words)
    for k, s in enumerate(st):
        for i in s:
            out[i] = f"S{stretch_label[k] + 1}"
    return out


def link_faces(words: list[dict], labels: list[str | None], tracks, n_frames: int, fps: float = 25.0,
               min_gap: float | None = None, audio=None, frames=None) -> dict[str, int]:
    """Map speaker label -> face track id, when one face scores clearly higher
    while that speaker talks than while others talk.

    Light-ASD is used when its weights and the clip audio and frames are present.
    Otherwise the link uses mouth-opening spread. The two scores are on different
    scales, so each has its own minimum gap.
    """
    from .face import speaking_score

    if not tracks:
        return {}
    scores = None
    if audio is not None and frames is not None:
        from .light_asd import available, score_tracks
        if available():
            scores = score_tracks(tracks, frames, audio, n_frames, fps)
            if min_gap is None:
                min_gap = 0.15
    if scores is None:
        scores = {t.id: speaking_score(t, n_frames) for t in tracks if len(t.frames) > fps}
        if min_gap is None:
            min_gap = 0.002
    links = {}
    for spk in sorted({l for l in labels if l}):
        talking = np.zeros(n_frames, dtype=bool)
        for w, l in zip(words, labels):
            if l == spk:
                talking[int(w["start"] * fps):int(np.ceil(w["end"] * fps))] = True
        best, best_gap = None, 0.0
        for tid, sc in scores.items():
            on, off = sc[talking & ~np.isnan(sc)], sc[~talking & ~np.isnan(sc)]
            if len(on) < fps or len(off) < fps:
                continue
            gap = float(np.mean(on) - np.mean(off))
            if gap > best_gap:
                best, best_gap = tid, gap
        if best is not None and best_gap >= min_gap:
            links[spk] = best
    return links
