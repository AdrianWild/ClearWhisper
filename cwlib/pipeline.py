"""End-to-end ClearWhisper pipeline: audio path, lip path, quality gate, fusion.

Each step returns plain word dicts so they can be cached and evaluated:
  {word, start, end, confidence (0..1, calibrated), confidence_raw, source, ...}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .asr import SR, has_audio_stream, load_audio, load_model, transcribe
from .confidence import ConfidenceModel, word_features
from .quality import assess

ROOT = Path(__file__).resolve().parent.parent


def _picture_streams(container) -> list:
    """Real video streams: cover art embedded in a sound file (MP3, M4A, FLAC) is not a picture to lip-read."""
    import av

    return [s for s in container.streams
            if s.type == "video" and not (s.disposition & av.stream.Disposition.attached_pic)]


def has_video_stream(path) -> bool:
    """True when the file has a real picture. Cover art in a sound file does not count."""
    import av

    with av.open(str(path)) as c:
        return bool(_picture_streams(c))


def video_duration(path) -> float:
    """Length of the picture in seconds, or 0 when the container does not say."""
    import av

    with av.open(str(path)) as c:
        if c.duration:
            return c.duration / 1e6
        vs = _picture_streams(c)
        return float(vs[0].duration * vs[0].time_base) if vs and vs[0].duration else 0.0


@dataclass
class Models:
    """Models loaded once and reused. Each method loads its model on the first call."""

    whisper_size: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    use_av: bool = False
    _cache: dict = field(default_factory=dict)

    def set_whisper_size(self, size: str):
        """Switch Whisper size and drop the model loaded for the previous size."""
        if size == self.whisper_size:
            return
        self._cache.pop("whisper", None)
        self._cache.pop("aconf", None)
        self.whisper_size = size

    def set_av(self, on: bool):
        """Turn the audio-visual reader on or off. Turning it off frees that model."""
        self.use_av = bool(on)
        if not self.use_av:
            self._cache.pop("av", None)

    def whisper(self):
        """The shipped faster-whisper model."""
        if "whisper" not in self._cache:
            self._cache["whisper"] = load_model(self.whisper_size, self.device, self.compute_type)
        return self._cache["whisper"]

    def specialist(self):
        """Models for languages the shipped Whisper model does not cover."""
        if "specialist" not in self._cache:
            from .specialist import Specialist
            self._cache["specialist"] = Specialist()
        return self._cache["specialist"]

    def audio_conf(self):
        """Fitted English sound-confidence model, or None when the file is missing."""
        if "aconf" not in self._cache:
            p = ROOT / "models" / f"confidence_{self.whisper_size}.json"
            self._cache["aconf"] = ConfidenceModel.load(p) if p.exists() else None
        return self._cache["aconf"]

    def aligner(self):
        """English forced aligner used to refine Whisper word times."""
        if "aligner" not in self._cache:
            from .align import Aligner
            self._cache["aligner"] = Aligner()
        return self._cache["aligner"]

    def lip_reader(self):
        """English Auto-AVSR lip reader."""
        if "lips" not in self._cache:
            from .vsr import LipReader
            self._cache["lips"] = LipReader()
        return self._cache["lips"]

    def av_reader(self):
        """English audio-visual reader. Loaded only when Advanced turns it on."""
        if "av" not in self._cache:
            from .avsr import AVReader
            self._cache["av"] = AVReader()
        return self._cache["av"]

    def english_reader(self, audio):
        """Choose the English reader. Returns (reader, use_fitted_confidence, note).

        The audio-visual reader runs only when it is turned on, its weights are
        present, and the clip has sound. Otherwise the shipped visual reader stays.
        """
        if not self.use_av:
            return self.lip_reader(), True, None
        from .avsr import available
        if not available():
            return self.lip_reader(), True, (
                "Audio-visual weights are not installed, so the visual lip reader was used."
            )
        if audio is None or len(audio) == 0:
            return self.lip_reader(), True, (
                "Audio-visual reading needs sound, so the visual lip reader was used."
            )
        return self.av_reader(), False, None

    def zh_lip_reader(self):
        """Chinese lip reader, run in its own process."""
        if "lips_zh" not in self._cache:
            from .vsr_zh import ZhLipReader
            self._cache["lips_zh"] = ZhLipReader()
        return self._cache["lips_zh"]

    def lip_conf(self):
        """Fitted English lip-confidence model, or None when the file is missing."""
        if "lconf" not in self._cache:
            from .vsr import VSR_FEATURES
            p = ROOT / "models" / "confidence_vsr.json"
            self._cache["lconf"] = ConfidenceModel.load(p, VSR_FEATURES) if p.exists() else None
        return self._cache["lconf"]


def audio_path(path, models: Models, language: str | None = None, align: bool = True, audio=None, progress=None):
    """Returns (words, regions, info, audio). words carry segment index.
    Pass `audio` to transcribe a waveform that has already been separated.
    progress, if given, is called with a fraction from 0 to 1."""
    def note(frac):
        if progress:
            progress(max(0.0, min(1.0, float(frac))))

    if audio is None:
        audio = load_audio(path)
    note(0.0)
    # Leave room on the bar for English alignment and alternate words, which run after Whisper.
    from .languages import get, uses_shipped_whisper, whisper_code
    chosen = get(language)
    if chosen is not None and not uses_shipped_whisper(language):
        segs, info = models.specialist().transcribe(chosen, audio, progress=lambda f: note(0.70 * f))
    else:
        segs, info = transcribe(
            models.whisper(), audio, whisper_code(language), progress=lambda f: note(0.70 * f))
        if chosen is not None:
            info.language = chosen.code
    raw_words = [word for segment in segs for word in segment["words"]]
    confidence_model = models.audio_conf()
    # The fitted confidence file was trained on English clips. Other languages
    # keep Whisper's own word probability until that language has its own file.
    use_fitted = confidence_model is not None and raw_words and info.language == "en"
    probabilities = (confidence_model.predict(word_features(segs, audio)) if use_fitted
                     else [word["probability"] for word in raw_words])
    regions = assess(audio, len(audio) / SR,
                     [{"start": word["start"], "end": word["end"], "conf": float(probability)}
                      for word, probability in zip(raw_words, probabilities)])
    note(0.75)
    aligned = False
    if align and info.language == "en" and raw_words:
        try:
            segs = models.aligner().align(audio, segs, progress=lambda f: note(0.75 + 0.15 * f))
            aligned = True
        except ImportError:
            pass
    words, word_index = [], 0
    for segment_index, segment in enumerate(segs):
        for word in segment["words"]:
            words.append({"word": word["word"], "start": float(word["start"]), "end": float(word["end"]),
                          "confidence": float(probabilities[word_index]),
                          "confidence_raw": float(word["probability"]),
                          "source": "audio", "segment": segment_index,
                          "aligned": bool(word.get("aligned", False)) if aligned else False})
            word_index += 1
    if info.language == "en" and words:
        from .nbest import add_audio_alternates
        add_audio_alternates(models.whisper(), audio, segs, words, "en",
                             progress=lambda f: note(0.90 + 0.10 * f))
    note(1.0)
    return words, regions, info, audio


def _speaking_face(tracks, frame_count, frames, audio, words):
    """The face linked to the voice with the most words, or the face on screen longest."""
    from .face import main_track

    if audio is None or not words or not tracks:
        return main_track(tracks, frame_count)
    try:
        from .speakers import label_words, link_faces

        labels = label_words(audio, words)
        links = link_faces(words, labels, tracks, frame_count, audio=audio, frames=frames)
    except Exception:
        return main_track(tracks, frame_count)
    if not links:
        return main_track(tracks, frame_count)
    counts = {}
    for label in labels:
        if label:
            counts[label] = counts.get(label, 0) + 1
    speaker = max(links, key=lambda label: counts.get(label, 0))
    chosen = next((track for track in tracks if track.id == links[speaker]), None)
    return chosen if chosen is not None else main_track(tracks, frame_count)


def lip_path(path, models: Models, min_coverage: float = 0.3, language: str | None = "en", tracked=None,
             audio=None, words=None):
    """Lip-read the speaking face. Returns (words, info dict).

    English uses Auto-AVSR and the fitted lip confidence. Chinese uses the
    CNVSRC reader and that model's own token probability. Other languages
    are not lip-read. Pass `tracked` as (tracks, frame count, frames) to reuse
    a face pass that already ran. Pass `audio` and `words` to lip-read the face
    linked to the main voice.
    """
    from .face import (READ_FACE_PX, face_width, join_broken_tracks, mouth_crops_from_points,
                       seen_stretches, speaking_score, track_faces)
    from .vsr import lip_read_track, vsr_word_features

    tracks, frame_count, frames = tracked if tracked is not None else track_faces(path)
    tracks = join_broken_tracks(tracks)
    main_face = _speaking_face(tracks, frame_count, frames, audio, words)
    info = {"frames": frame_count, "faces": len(tracks),
            "coverage": (len(main_face.frames) / frame_count) if main_face and frame_count else 0.0}
    if main_face is None or info["coverage"] < min_coverage:
        return [], info
    if face_width(main_face) < READ_FACE_PX:
        info["skipped"] = "face too small to lip-read"
        return [], info
    chinese = language == "zh"
    fitted = True
    note = None
    if chinese:
        reader = models.zh_lip_reader()
    else:
        reader, fitted, note = models.english_reader(audio)
        if note:
            info["note"] = note
    lip_confidence = None if chinese or not fitted else models.lip_conf()
    seen = np.zeros(frame_count, dtype=bool)
    seen[np.array(main_face.frames)] = True
    motion = speaking_score(main_face, frame_count)
    out = []
    # Read only the frames where the face was found. A gap stays unread.
    for start, end in seen_stretches(main_face):
        stretch_frames = [frames[frame] for frame in main_face.frames[start:end]]
        points = np.stack(main_face.points4[start:end])
        crops = mouth_crops_from_points(stretch_frames, points)
        stretch_motion = motion[main_face.frames[start]:main_face.frames[end - 1] + 1]
        window_audio = None
        if not chinese and not fitted and audio is not None:
            from .asr import SR
            a = int(round(main_face.frames[start] / 25.0 * SR))
            b = int(round((main_face.frames[end - 1] + 1) / 25.0 * SR))
            window_audio = audio[a:b]
        words_here = lip_read_track(reader, crops, stretch_motion, audio=window_audio)
        if not words_here:
            continue
        features = vsr_word_features(words_here, seen[main_face.frames[start]:main_face.frames[end - 1] + 1],
                                     stretch_motion)
        probabilities = (lip_confidence.predict(features) if (lip_confidence and words_here)
                         else [word["p_dec_mean"] for word in words_here])
        offset = main_face.frames[start] / 25.0
        for word, probability in zip(words_here, probabilities):
            record = {"word": word["word"], "start": float(word["start"]) + offset,
                      "end": float(word["end"]) + offset,
                      "confidence": float(probability), "confidence_raw": float(word["p_dec_mean"]),
                      "source": "lips", "face_track": main_face.id}
            if word.get("alternates"):
                record["alternates"] = word["alternates"]
            out.append(record)
    return out, info
