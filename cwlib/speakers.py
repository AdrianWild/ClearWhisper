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

_speaker_encoder = None


def _encoder():
    """The speaker model, loaded once."""
    global _speaker_encoder
    if _speaker_encoder is None:
        from speechbrain.inference.speaker import EncoderClassifier

        _speaker_encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                                          savedir="models/hf/spkrec-ecapa-voxceleb",
                                                          run_opts={"device": "cpu"})
    return _speaker_encoder


def stretches(words: list[dict]) -> list[list[int]]:
    """Group word indices into stretches split at pauses / max length."""
    groups, current = [], []
    # Each word joins the current stretch, or starts a new one at a pause or the length limit.
    for index, word in enumerate(words):
        if current:
            previous = words[current[-1]]
            pause = word["start"] - previous["end"] > PAUSE
            too_long = word["end"] - words[current[0]]["start"] > MAX_STRETCH
            if pause or too_long:
                groups.append(current)
                current = []
        current.append(index)
    # The last stretch is kept when the words end inside it.
    if current:
        groups.append(current)
    return groups


def embed(audio: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    """One unit voiceprint for each time span."""
    import torch

    encoder = _encoder()
    voiceprints = []
    # Each span is cut from the sound and turned into one voiceprint.
    for start, end in spans:
        sample_start, sample_end = int(start * SR), int(end * SR)
        segment = audio[sample_start:sample_end]
        # A span shorter than 0.3 s is padded from the sound around it.
        if len(segment) < int(0.3 * SR):
            pad = int(0.3 * SR) - len(segment)
            segment = audio[max(0, sample_start - pad // 2): sample_end + pad - pad // 2]
        with torch.inference_mode():
            voiceprint = encoder.encode_batch(
                torch.from_numpy(np.ascontiguousarray(segment)).float()[None])[0, 0].cpu().numpy()
        voiceprints.append(voiceprint / (np.linalg.norm(voiceprint) + 1e-9))
    return np.array(voiceprints)


def cluster(voiceprints: np.ndarray, weights: np.ndarray, threshold: float = DIST_THRESHOLD) -> np.ndarray:
    """Group voiceprints. Label 0 is the speaker with the most speaking time."""
    from sklearn.cluster import AgglomerativeClustering

    # One voiceprint is one speaker.
    if len(voiceprints) == 1:
        return np.zeros(1, dtype=int)
    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold, metric="cosine",
                                     linkage="average").fit_predict(voiceprints)
    # order labels by total speaking time, so S1 is the main speaker
    order = sorted(set(labels), key=lambda label: -weights[labels == label].sum())
    remap = {label: rank for rank, label in enumerate(order)}
    return np.array([remap[label] for label in labels])


def label_words(audio: np.ndarray, words: list[dict], threshold: float = DIST_THRESHOLD) -> list[str | None]:
    """Speaker label ('S1', 'S2', ...) per word."""
    # No words means there is no speaker to label.
    if not words:
        return []
    groups = stretches(words)
    spans = [(words[group[0]]["start"], words[group[-1]]["end"]) for group in groups]
    durations = np.array([end - start for start, end in spans])
    long_indexes = [index for index, duration in enumerate(durations) if duration >= MIN_STRETCH] or list(range(len(groups)))
    voiceprints = embed(audio, [spans[index] for index in long_indexes])
    labels = cluster(voiceprints, durations[long_indexes], threshold)
    stretch_label = {}
    # Each long stretch keeps the cluster label.
    for index, label in zip(long_indexes, labels):
        stretch_label[index] = int(label)
    # A short stretch takes the label of the nearest long stretch in time.
    for index in range(len(groups)):
        if index not in stretch_label:
            midpoint = sum(spans[index]) / 2
            nearest = min(long_indexes, key=lambda other: abs(sum(spans[other]) / 2 - midpoint))
            stretch_label[index] = stretch_label[nearest]
    word_labels: list[str | None] = [None] * len(words)
    # Every word in a stretch gets that stretch's speaker label.
    for index, group in enumerate(groups):
        # Give every word in this stretch the stretch's speaker label.
        for word_index in group:
            word_labels[word_index] = f"S{stretch_label[index] + 1}"
    return word_labels


def link_faces(words: list[dict], labels: list[str | None], tracks, n_frames: int, fps: float = 25.0,
               min_gap: float | None = None, audio=None, frames=None) -> dict[str, int]:
    """Map speaker label -> face track id, when one face scores clearly higher
    while that speaker talks than while others talk.

    Light-ASD is used when its weights and the clip audio and frames are present.
    Otherwise the link uses mouth-opening spread. The two scores are on different
    scales, so each has its own minimum gap.
    """
    from .face import speaking_score

    # No faces means there is nothing to link.
    if not tracks:
        return {}
    scores = None
    # Light-ASD is used when the sound, the frames, and the weights are all present.
    if audio is not None and frames is not None:
        from .light_asd import available, score_tracks
        if available():
            scores = score_tracks(tracks, frames, audio, n_frames, fps)
            if min_gap is None:
                min_gap = 0.15
    # Without those scores, mouth-opening spread is the fallback.
    if scores is None:
        scores = {track.id: speaking_score(track, n_frames) for track in tracks if len(track.frames) > fps}
        if min_gap is None:
            min_gap = 0.002
    links = {}
    # Each speaker is linked to the face that scores clearly higher while that speaker talks.
    for speaker in sorted({label for label in labels if label}):
        talking = np.zeros(n_frames, dtype=bool)
        # The frames covered by this speaker's words are marked as talking.
        for word, label in zip(words, labels):
            if label == speaker:
                talking[int(word["start"] * fps):int(np.ceil(word["end"] * fps))] = True
        best_track, best_gap = None, 0.0
        # Each face is scored while this speaker talks and while this speaker is silent.
        for track_id, track_scores in scores.items():
            while_talking = track_scores[talking & ~np.isnan(track_scores)]
            while_silent = track_scores[~talking & ~np.isnan(track_scores)]
            # A face with less than a second of scored frames on either side is not judged.
            if len(while_talking) < fps or len(while_silent) < fps:
                continue
            gap = float(np.mean(while_talking) - np.mean(while_silent))
            if gap > best_gap:
                best_track, best_gap = track_id, gap
        # The face is linked only when its gap clears the minimum.
        if best_track is not None and best_gap >= min_gap:
            links[speaker] = best_track
    return links
