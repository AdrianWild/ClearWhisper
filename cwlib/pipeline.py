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
    import av

    with av.open(str(path)) as c:
        return bool(_picture_streams(c))


def video_duration(path) -> float:
    import av

    with av.open(str(path)) as c:
        if c.duration:
            return c.duration / 1e6
        vs = _picture_streams(c)
        return float(vs[0].duration * vs[0].time_base) if vs and vs[0].duration else 0.0


@dataclass
class Models:
    whisper_size: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    _cache: dict = field(default_factory=dict)

    def whisper(self):
        if "whisper" not in self._cache:
            self._cache["whisper"] = load_model(self.whisper_size, self.device, self.compute_type)
        return self._cache["whisper"]

    def specialist(self):
        if "specialist" not in self._cache:
            from .specialist import Specialist
            self._cache["specialist"] = Specialist()
        return self._cache["specialist"]

    def audio_conf(self):
        if "aconf" not in self._cache:
            p = ROOT / "models" / f"confidence_{self.whisper_size}.json"
            self._cache["aconf"] = ConfidenceModel.load(p) if p.exists() else None
        return self._cache["aconf"]

    def aligner(self):
        if "aligner" not in self._cache:
            from .align import Aligner
            self._cache["aligner"] = Aligner()
        return self._cache["aligner"]

    def lip_reader(self):
        if "lips" not in self._cache:
            from .vsr import LipReader
            self._cache["lips"] = LipReader()
        return self._cache["lips"]

    def zh_lip_reader(self):
        if "lips_zh" not in self._cache:
            from .vsr_zh import ZhLipReader
            self._cache["lips_zh"] = ZhLipReader()
        return self._cache["lips_zh"]

    def lip_conf(self):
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
    raw = [w for s in segs for w in s["words"]]
    cm = models.audio_conf()
    # The fitted confidence file was trained on English clips. Other languages
    # keep Whisper's own word probability until that language has its own file.
    use_fitted = cm is not None and raw and info.language == "en"
    probs = cm.predict(word_features(segs, audio)) if use_fitted else [w["probability"] for w in raw]
    regions = assess(audio, len(audio) / SR,
                     [{"start": w["start"], "end": w["end"], "conf": float(q)} for w, q in zip(raw, probs)])
    note(0.75)
    aligned = False
    if align and info.language == "en" and raw:
        try:
            segs = models.aligner().align(audio, segs, progress=lambda f: note(0.75 + 0.15 * f))
            aligned = True
        except ImportError:
            pass
    words, k = [], 0
    for si, s in enumerate(segs):
        for w in s["words"]:
            words.append({"word": w["word"], "start": float(w["start"]), "end": float(w["end"]),
                          "confidence": float(probs[k]), "confidence_raw": float(w["probability"]),
                          "source": "audio", "segment": si,
                          "aligned": bool(w.get("aligned", False)) if aligned else False})
            k += 1
    if info.language == "en" and words:
        from .nbest import add_audio_alternates
        add_audio_alternates(models.whisper(), audio, segs, words, "en",
                             progress=lambda f: note(0.90 + 0.10 * f))
    note(1.0)
    return words, regions, info, audio


def lip_path(path, models: Models, min_coverage: float = 0.3, language: str | None = "en"):
    """Lip-read the main face. Returns (words, info dict).

    English uses Auto-AVSR and the fitted lip confidence. Chinese uses the
    CNVSRC reader and that model's own token probability. Other languages
    are not lip-read.
    """
    from .face import main_track, mouth_crops, speaking_score, track_faces
    from .vsr import lip_read_track, vsr_word_features

    tracks, n, frames = track_faces(path)
    m = main_track(tracks, n)
    info = {"frames": n, "faces": len(tracks), "coverage": (len(m.frames) / n) if m and n else 0.0}
    if m is None or info["coverage"] < min_coverage:
        return [], info
    crops = mouth_crops(frames, m)
    motion = speaking_score(m, n)
    chinese = language == "zh"
    reader = models.zh_lip_reader() if chinese else models.lip_reader()
    words = lip_read_track(reader, crops, motion)
    seen = np.zeros(n, dtype=bool)
    seen[np.array(m.frames)] = True
    cm = None if chinese else models.lip_conf()
    feats = vsr_word_features(words, seen, motion)
    probs = cm.predict(feats) if (cm and words) else [w["p_dec_mean"] for w in words]
    out = []
    for w, q in zip(words, probs):
        rec = {"word": w["word"], "start": float(w["start"]), "end": float(w["end"]),
               "confidence": float(q), "confidence_raw": float(w["p_dec_mean"]), "source": "lips",
               "face_track": m.id}
        if w.get("alternates"):
            rec["alternates"] = w["alternates"]
        out.append(rec)
    return out, info
