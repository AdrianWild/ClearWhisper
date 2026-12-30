"""End-to-end ClearWhisper pipeline: audio path, lip path, quality gate, fusion.

Each step returns plain word dicts so they can be cached and evaluated:
  {word, start, end, confidence (0..1, calibrated), confidence_raw, source, ...}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .asr import SR, load_audio, load_model, transcribe
from .confidence import ConfidenceModel, word_features
from .quality import assess

ROOT = Path(__file__).resolve().parent.parent


def _picture_streams(container) -> list:
    """Real video streams: cover art embedded in a sound file (MP3, M4A, FLAC) is not a picture to lip-read."""
    import av

    return [stream for stream in container.streams
            if stream.type == "video" and not (stream.disposition & av.stream.Disposition.attached_pic)]


def has_video_stream(path) -> bool:
    """True when the file has a real picture. Cover art in a sound file does not count."""
    import av

    with av.open(str(path)) as container:
        return bool(_picture_streams(container))


def video_duration(path) -> float:
    """Length of the picture in seconds, or 0 when the container does not say."""
    import av

    with av.open(str(path)) as container:
        # The container duration is in microseconds when it is present.
        if container.duration:
            return container.duration / 1e6
        picture_streams = _picture_streams(container)
        # Otherwise the first picture stream's own duration is used.
        if picture_streams and picture_streams[0].duration:
            return float(picture_streams[0].duration * picture_streams[0].time_base)
        return 0.0


@dataclass
class Models:
    """Models loaded once and reused. Each method loads its model on the first call."""

    whisper_size: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    lip_model: str = "auto_avsr"
    av_model: str = "off"
    _cache: dict = field(default_factory=dict)

    @property
    def use_av(self) -> bool:
        """True when an audio-visual reader is selected."""
        return self.av_model != "off"

    def set_whisper_size(self, size: str):
        """Switch Whisper size and drop the model loaded for the previous size."""
        # The same size is already loaded, so nothing is dropped.
        if size == self.whisper_size:
            return
        # Drop every loaded Whisper size. The next file loads the size it needs.
        for key in [key for key in self._cache if isinstance(key, tuple) and key[0] == "whisper"]:
            self._cache.pop(key, None)
        self._cache.pop("whisper", None)
        self._cache.pop("aconf", None)
        self.whisper_size = size

    def set_lip_model(self, name: str):
        """Switch the visual lip reader and drop the model loaded for the previous one."""
        # The same reader is already chosen, so nothing is dropped.
        if name == self.lip_model:
            return
        self._cache.pop("lips", None)
        self._cache.pop("usr2_v", None)
        self.lip_model = name

    def set_av(self, on: bool):
        """Turn the default audio-visual reader on or off. Kept for the older switch."""
        self.set_av_model("auto_avsr" if on else "off")

    def set_av_model(self, name: str):
        """Switch the audio-visual reader. `off` frees the loaded audio-visual model."""
        # The same reader is already chosen, so nothing is dropped.
        if name == self.av_model:
            return
        self._cache.pop("av", None)
        self._cache.pop("usr2_av", None)
        self._cache.pop("avhubert", None)
        self.av_model = name

    def whisper(self, language: str | None = None):
        """The faster-whisper model for this language.

        Arabic uses large-v3-turbo when the speech model is left at the default small.
        """
        from .languages import whisper_size_for

        size = whisper_size_for(language, self.whisper_size)
        key = ("whisper", size)
        # Each size stays loaded, so a later English file does not reload small.
        if key not in self._cache:
            self._cache[key] = load_model(size, self.device, self.compute_type)
        return self._cache[key]

    def specialist(self):
        """Models for languages the shipped Whisper model does not cover."""
        if "specialist" not in self._cache:
            from .specialist import Specialist
            self._cache["specialist"] = Specialist()
        return self._cache["specialist"]

    def audio_conf(self):
        """Fitted English sound-confidence model, or None when the file is missing."""
        if "aconf" not in self._cache:
            model_path = ROOT / "models" / f"confidence_{self.whisper_size}.json"
            self._cache["aconf"] = ConfidenceModel.load(model_path) if model_path.exists() else None
        return self._cache["aconf"]

    def aligner(self):
        """English forced aligner used to refine Whisper word times."""
        if "aligner" not in self._cache:
            from .align import Aligner
            self._cache["aligner"] = Aligner()
        return self._cache["aligner"]

    def lip_reader(self):
        """English visual lip reader chosen in Advanced."""
        # USR 2.0 Huge is used only when its weights are installed. Otherwise the default reader stays.
        if self.lip_model == "usr2_huge":
            from .usr2 import Usr2Reader, available
            if available():
                if "usr2_v" not in self._cache:
                    self._cache["usr2_v"] = Usr2Reader("v", device=self.device)
                return self._cache["usr2_v"]
        if "lips" not in self._cache:
            from .vsr import LipReader
            self._cache["lips"] = LipReader(device=self.device)
        return self._cache["lips"]

    def av_reader(self):
        """English audio-visual reader chosen in Advanced."""
        # Each chosen audio-visual reader is loaded once and kept.
        if self.av_model == "usr2_huge":
            if "usr2_av" not in self._cache:
                from .usr2 import Usr2Reader
                self._cache["usr2_av"] = Usr2Reader("av", device=self.device)
            return self._cache["usr2_av"]
        if self.av_model == "avhubert":
            if "avhubert" not in self._cache:
                from .avhubert import AvHubertReader
                self._cache["avhubert"] = AvHubertReader(device=self.device)
            return self._cache["avhubert"]
        if "av" not in self._cache:
            from .avsr import AVReader
            self._cache["av"] = AVReader(device=self.device)
        return self._cache["av"]

    def _visual_reader(self):
        """Return the visual reader, and whether its fitted lip scores apply."""
        note = None
        # A missing USR 2.0 weight falls back to the default visual reader, and the note says so.
        if self.lip_model == "usr2_huge":
            from .usr2 import available
            if not available():
                note = "USR 2.0 Huge weights are not installed, so the default visual lip reader was used."
        reader = self.lip_reader()
        fitted = type(reader).__name__ == "LipReader"
        return reader, fitted, note

    def _av_ready(self) -> str | None:
        """Return a fallback note when the chosen audio-visual reader cannot run."""
        # Each audio-visual choice reports why it cannot run, or None when it can.
        if self.av_model == "usr2_huge":
            from .usr2 import available
            if not available():
                return "USR 2.0 Huge weights are not installed, so the chosen lip reader was used."
            return None
        if self.av_model == "avhubert":
            from .avhubert import missing_reason
            return missing_reason()
        from .avsr import available
        if not available():
            return "Audio-visual weights are not installed, so the visual lip reader was used."
        return None

    def english_reader(self, audio):
        """Choose the English reader. Returns (reader, use_fitted_confidence, note).

        The audio-visual reader runs only when it is chosen, its weights are
        present, and the clip has sound. Otherwise the chosen visual reader stays.
        """
        # With no audio-visual reader chosen, the visual reader is the English reader.
        if self.av_model == "off":
            return self._visual_reader()
        note = self._av_ready()
        # A reader that cannot run falls back to the visual reader.
        if note:
            reader, fitted, visual_note = self._visual_reader()
            return reader, fitted, visual_note or note
        # An audio-visual reader needs sound. Without it the visual reader is used.
        if audio is None or len(audio) == 0:
            reader, fitted, visual_note = self._visual_reader()
            return reader, fitted, visual_note or (
                "Audio-visual reading needs sound, so the visual lip reader was used."
            )
        return self.av_reader(), False, None

    def zh_lip_reader(self):
        """Chinese lip reader, run in its own process."""
        if "lips_zh" not in self._cache:
            from .vsr_zh import ZhLipReader
            self._cache["lips_zh"] = ZhLipReader()
        return self._cache["lips_zh"]

    def multi_lip_reader(self):
        """Spanish, French, Arabic, and Chinese lip reader, run in its own process."""
        if "lips_multi" not in self._cache:
            from .vsr_multi import MultiLipReader
            self._cache["lips_multi"] = MultiLipReader()
        return self._cache["lips_multi"]

    def lip_conf(self):
        """Fitted English lip-confidence model, or None when the file is missing."""
        if "lconf" not in self._cache:
            from .vsr import VSR_FEATURES
            model_path = ROOT / "models" / "confidence_vsr.json"
            self._cache["lconf"] = ConfidenceModel.load(model_path, VSR_FEATURES) if model_path.exists() else None
        return self._cache["lconf"]


def audio_path(path, models: Models, language: str | None = None, align: bool = True, audio=None, progress=None):
    """Returns (words, regions, info, audio). words carry segment index.
    Pass `audio` to transcribe a waveform that has already been separated.
    progress, if given, is called with a fraction from 0 to 1."""
    def note(fraction):
        """Report progress when the caller asked for it."""
        if progress:
            progress(max(0.0, min(1.0, float(fraction))))

    # A caller that already has the waveform does not load the file again.
    if audio is None:
        audio = load_audio(path)
    note(0.0)
    # Leave room on the bar for English alignment and alternate words, which run after Whisper.
    from .languages import get, uses_shipped_whisper, whisper_code
    chosen = get(language)
    # A language with its own model is read by that model. Every other language uses Whisper.
    if chosen is not None and not uses_shipped_whisper(language):
        segments, info = models.specialist().transcribe(
            chosen, audio, progress=lambda fraction: note(0.70 * fraction))
    else:
        segments, info = transcribe(
            models.whisper(language), audio, whisper_code(language),
            progress=lambda fraction: note(0.70 * fraction))
        if chosen is not None:
            info.language = chosen.code
            if chosen.note:
                info.note = chosen.note
    raw_words = [word for segment in segments for word in segment["words"]]
    confidence_model = models.audio_conf()
    # The fitted confidence file was trained on English clips. Other languages
    # keep Whisper's own word probability until that language has its own file.
    use_fitted = confidence_model is not None and raw_words and info.language == "en"
    probabilities = (confidence_model.predict(word_features(segments, audio)) if use_fitted
                     else [word["probability"] for word in raw_words])
    regions = assess(audio, len(audio) / SR,
                     [{"start": word["start"], "end": word["end"], "conf": float(probability)}
                      for word, probability in zip(raw_words, probabilities)])
    note(0.75)
    aligned = False
    # English word times are refined when the aligner is installed.
    if align and info.language == "en" and raw_words:
        try:
            segments = models.aligner().align(
                audio, segments, progress=lambda fraction: note(0.75 + 0.15 * fraction))
            aligned = True
        except ImportError:
            pass
    words, word_index = [], 0
    # Each segment's words become one record, with the confidence chosen above.
    for segment_index, segment in enumerate(segments):
        # The words of this segment keep the segment number and the matching confidence.
        for word in segment["words"]:
            words.append({"word": word["word"], "start": float(word["start"]), "end": float(word["end"]),
                          "confidence": float(probabilities[word_index]),
                          "confidence_raw": float(word["probability"]),
                          "source": "audio", "segment": segment_index,
                          "aligned": bool(word.get("aligned", False)) if aligned else False})
            word_index += 1
    # English words also keep the other readings Whisper proposed.
    if info.language == "en" and words:
        from .nbest import add_audio_alternates
        add_audio_alternates(models.whisper(), audio, segments, words, "en",
                             progress=lambda fraction: note(0.90 + 0.10 * fraction))
    note(1.0)
    return words, regions, info, audio


def _speaking_face(tracks, frame_count, frames, audio, words):
    """The face linked to the voice with the most words, or the face on screen longest."""
    from .face import main_track

    # Without sound, words, or faces, the face on screen longest is the one to read.
    if audio is None or not words or not tracks:
        return main_track(tracks, frame_count)
    try:
        from .speakers import label_words, link_faces

        labels = label_words(audio, words)
        links = link_faces(words, labels, tracks, frame_count, audio=audio, frames=frames)
    except Exception:
        # A missing speaker model leaves the face on screen longest.
        return main_track(tracks, frame_count)
    # No link means no face was matched to a voice.
    if not links:
        return main_track(tracks, frame_count)
    counts = {}
    # Each labelled word adds one to that speaker's count.
    for label in labels:
        if label:
            counts[label] = counts.get(label, 0) + 1
    speaker = max(links, key=lambda label: counts.get(label, 0))
    chosen = next((track for track in tracks if track.id == links[speaker]), None)
    return chosen if chosen is not None else main_track(tracks, frame_count)


def lip_path(path, models: Models, min_coverage: float = 0.3, language: str | None = "en", tracked=None,
             audio=None, words=None):
    """Lip-read the speaking face. Returns (words, info dict).

    English uses Auto-AVSR and the fitted lip confidence. Spanish, French,
    Arabic, and Chinese use the multilingual reader and that model's own token
    probability. Chinese falls back to the CNVSRC reader when the multilingual
    weights are missing. Other languages are not lip-read. Pass `tracked` as
    (tracks, frame count, frames) to reuse a face pass that already ran. Pass
    `audio` and `words` to lip-read the face linked to the main voice.
    """
    from .face import (READ_FACE_PX, face_width, join_broken_tracks, mouth_crops_from_points,
                       seen_stretches, speaking_score, track_faces)
    from .vsr import lip_read_track, vsr_word_features

    tracks, frame_count, frames = tracked if tracked is not None else track_faces(path)
    tracks = join_broken_tracks(tracks)
    main_face = _speaking_face(tracks, frame_count, frames, audio, words)
    info = {"frames": frame_count, "faces": len(tracks),
            "coverage": (len(main_face.frames) / frame_count) if main_face and frame_count else 0.0}
    # A face seen too briefly is not lip-read.
    if main_face is None or info["coverage"] < min_coverage:
        return [], info
    # A face narrower than the reading limit is left unread.
    if face_width(main_face) < READ_FACE_PX:
        info["skipped"] = "face too small to lip-read"
        return [], info
    from .vsr_multi import available as multi_lips_available, reads as multi_lips_reads

    multilingual = multi_lips_reads(language) and multi_lips_available()
    chinese_fallback = language == "zh" and not multilingual
    separate_reader = multilingual or chinese_fallback
    fitted = True
    note = None
    # Spanish, French, Arabic, and Chinese use their own reader. English uses the reader chosen for this run.
    if multilingual:
        reader = models.multi_lip_reader()
        reader.language = language
    elif chinese_fallback:
        reader = models.zh_lip_reader()
    else:
        reader, fitted, note = models.english_reader(audio)
        if note:
            info["note"] = note
    lip_confidence = None if separate_reader or not fitted else models.lip_conf()
    seen = np.zeros(frame_count, dtype=bool)
    seen[np.array(main_face.frames)] = True
    motion = speaking_score(main_face, frame_count)
    lip_words = []
    # Read only the frames where the face was found. A gap stays unread.
    for start, end in seen_stretches(main_face):
        stretch_frames = [frames[frame] for frame in main_face.frames[start:end]]
        points = np.stack(main_face.points4[start:end])
        crops = mouth_crops_from_points(stretch_frames, points)
        stretch_motion = motion[main_face.frames[start]:main_face.frames[end - 1] + 1]
        window_audio = None
        # An audio-visual reader also hears the sound that lines up with this stretch.
        if not separate_reader and getattr(reader, "needs_audio", False) and audio is not None:
            from .asr import SR
            sound_start = int(round(main_face.frames[start] / 25.0 * SR))
            sound_end = int(round((main_face.frames[end - 1] + 1) / 25.0 * SR))
            window_audio = audio[sound_start:sound_end]
        words_here = lip_read_track(reader, crops, stretch_motion, audio=window_audio)
        # A stretch that produced no words adds nothing.
        if not words_here:
            continue
        features = vsr_word_features(words_here, seen[main_face.frames[start]:main_face.frames[end - 1] + 1],
                                     stretch_motion)
        probabilities = (lip_confidence.predict(features) if (lip_confidence and words_here)
                         else [word["p_dec_mean"] for word in words_here])
        offset = main_face.frames[start] / 25.0
        # Each word is moved from stretch time onto the file's timeline.
        for word, probability in zip(words_here, probabilities):
            record = {"word": word["word"], "start": float(word["start"]) + offset,
                      "end": float(word["end"]) + offset,
                      "confidence": float(probability), "confidence_raw": float(word["p_dec_mean"]),
                      "source": "lips", "face_track": main_face.id}
            if word.get("alternates"):
                record["alternates"] = word["alternates"]
            lip_words.append(record)
    return lip_words, info
