"""One opened file in the ClearWhisper review window (clearwhisper_ui.py).

Holds everything the window shows: the spectrogram, the words from sound, the
tracked faces with their meshes, the face(s) picked for lip reading, any manual
corrections, and the lip-read / combined words. Long steps run on a worker thread;
the window polls `state()`.

Picking lips
  * selection: one or more face tracks (several = the same person, tracked in pieces).
  * keyframes on a tracked face: the 4 alignment points (eyes, nose, mouth) as the
    user placed them on one frame. The difference from the tracker's points is
    carried linearly between keyframes and fades to zero over FADE frames outside.
  * manual face: a face the tracker missed. Its keyframes are the points themselves;
    between keyframes they move linearly. With one keyframe it covers the whole file,
    otherwise first keyframe to last.
Lip reading runs per stretch where the selection is on screen (gaps up to GAP frames
are bridged), so nothing is read from frames where the face isn't there.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .asr import SR, has_audio_stream, load_audio
from .face import (FPS, MESH_SCALE, FaceTracker, Track, assign_detections, crop_frame, crop_quad,
                   crop_transform, read_frames, speaking_score, stable_reference)
from .pipeline import ROOT, Models, _picture_streams, audio_path, has_video_stream, video_duration
from .sections import (SOUND_OVERLAP, clean_sections, clip_regions, clock, merge_regions,
                       offset_times, section_spans, word_in_span)

LIP_MODEL = ROOT / "models" / "auto_avsr" / "vsr_trlrs2lrs3vox2avsp_base.pth"
FADE = 25            # frames over which a correction fades out beyond the outermost keyframes
GAP = 25             # frames a selected face may be missing without ending the stretch
MIN_STRETCH = 10     # frames; shorter stretches aren't lip-read
MIN_TRACK = 8        # frames; shorter tracks aren't listed
MANUAL_BASE = 1000   # ids of manual faces start here
FOCUS_MARGIN = 0.15  # an area the user draws is widened by this share on every side
FOCUS_MIN = 48       # pixels; smaller areas are refused
# Below this face width (pixels in the original picture) lip reading is flagged as unlikely
# to work. Measured here: unrelated text at ~28 px, about one word in three right at ~70 px
# (docs/reports/Upscaling faces before lip reading.md).
SMALL_FACE_PX = 50
SPEC_BINS = 257
SPEC_MAX_COLS = 180_000


def prefetch_frames(path, fps: float = FPS, ahead: int = 8):
    """Decode frames on a worker thread so tracking or cropping can use the previous frame."""
    pending: queue.Queue = queue.Queue(maxsize=ahead)
    failure: list[BaseException] = []

    def run():
        try:
            for item in read_frames(path, fps):
                pending.put(item)
        except BaseException as e:  # noqa: BLE001
            failure.append(e)
        finally:
            pending.put(None)

    threading.Thread(target=run, daemon=True).start()
    while True:
        item = pending.get()
        if item is None:
            if failure:
                raise failure[0]
            return
        yield item

PLAYABLE_VIDEO = {".mp4", ".m4v", ".mov", ".webm"}
# Sound files every current browser plays as they are: extension -> codecs. Anything
# else (AIFF, WMA, Apple Lossless, raw AAC, CAF, ...) gets a temporary AAC copy for
# playback only; the analysis always reads the original file.
PLAYABLE_AUDIO = {
    ".wav": {"pcm_s16le", "pcm_u8", "pcm_s24le", "pcm_s32le", "pcm_f32le"},
    ".mp3": {"mp3", "mp3float"}, ".m4a": {"aac"}, ".flac": {"flac"},
    ".ogg": {"vorbis", "opus"}, ".oga": {"vorbis", "opus"}, ".opus": {"opus"},
}
MEDIA_EXT = PLAYABLE_VIDEO | set(PLAYABLE_AUDIO) | {
    ".mkv", ".avi", ".mpg", ".mpeg", ".wmv", ".flv", ".ts", ".mts", ".3gp",
    ".aac", ".wma", ".aiff", ".aif", ".aifc", ".caf", ".m4b", ".mka", ".weba", ".amr", ".au", ".ac3", ".mp2", ".wv", ".ape"}


def browser_playable(path: Path) -> bool:
    import av

    ext = path.suffix.lower()
    with av.open(str(path)) as c:
        v = [s.codec_context.name for s in _picture_streams(c)]
        a = [s.codec_context.name for s in c.streams if s.type == "audio"]
    if v:
        return (ext in PLAYABLE_VIDEO and v[0] in ("h264", "vp8", "vp9", "av1")
                and (not a or a[0] in ("aac", "mp3", "opus", "vorbis")))
    return bool(a) and a[0] in PLAYABLE_AUDIO.get(ext, ())


def make_preview(src: Path, dst: Path, audio: np.ndarray | None, has_video: bool, progress=None):
    """A copy any browser can play: H.264 at 25 fps (the same frames the analysis sees)
    plus 16 kHz mono AAC."""
    from fractions import Fraction

    import av

    with av.open(str(dst), "w") as out:
        a_stream = None
        if audio is not None and len(audio):
            a_stream = out.add_stream("aac", rate=SR)
            a_stream.layout = "mono"
        pos = 0

        def push_audio(upto: int | None):
            nonlocal pos
            end = len(audio) if upto is None else min(len(audio), upto)
            while pos < end and (upto is None or end - pos >= 1024):
                chunk = np.ascontiguousarray(audio[pos:pos + 1024], dtype=np.float32)
                fr = av.AudioFrame.from_ndarray(chunk[None, :], format="fltp", layout="mono")
                fr.sample_rate, fr.pts, fr.time_base = SR, pos, Fraction(1, SR)
                pos += len(chunk)
                for pkt in a_stream.encode(fr):
                    out.mux(pkt)

        if has_video:
            vs = None
            for i, (t, rgb) in enumerate(read_frames(src)):
                if vs is None:
                    h, w = rgb.shape[:2]
                    vs = out.add_stream("libx264", rate=int(FPS), options={"crf": "20", "preset": "veryfast"})
                    vs.width, vs.height, vs.pix_fmt = w - w % 2, h - h % 2, "yuv420p"
                fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb[:vs.height, :vs.width]), format="rgb24")
                fr.pts, fr.time_base = i, Fraction(1, int(FPS))
                for pkt in vs.encode(fr):
                    out.mux(pkt)
                if a_stream is not None:
                    push_audio(int((t + 1 / FPS) * SR))
                if progress and i % 25 == 0:
                    progress(t)
            if vs is not None:
                for pkt in vs.encode():
                    out.mux(pkt)
        if a_stream is not None:
            push_audio(None)
            for pkt in a_stream.encode():
                out.mux(pkt)


def spectrogram(audio: np.ndarray):
    """(uint8 array (SPEC_BINS, cols): 0 = 80 dB below the loudest, 255 = loudest;
    low frequencies first, seconds per column)."""
    from scipy.signal import stft

    hop = 160
    while len(audio) / hop > SPEC_MAX_COLS:
        hop *= 2
    nper = max(400, hop * 2)
    nfft = 512 if nper <= 512 else nper
    _, _, z = stft(audio.astype(np.float32), fs=SR, nperseg=nper, noverlap=nper - hop, nfft=nfft,
                   window="hann", boundary="zeros", padded=False)
    mag = np.abs(z).astype(np.float32)
    if mag.shape[0] != SPEC_BINS:  # pool to a fixed number of frequency rows
        k = (mag.shape[0] - 1) // (SPEC_BINS - 1)
        mag = np.vstack([mag[:1], mag[1:1 + (SPEC_BINS - 1) * k].reshape(SPEC_BINS - 1, k, -1).max(1)])
    db = 20 * np.log10(mag + 1e-7)
    top = float(np.percentile(db, 99.9)) if db.size else 0.0
    img = np.clip((db - (top - 80.0)) / 80.0, 0, 1)
    return (img * 255).astype(np.uint8), hop / SR


def grab_frame(path: Path, t: float) -> np.ndarray | None:
    """The decoded RGB frame nearest to time t."""
    import av

    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        try:
            c.seek(max(0, int((t - 1.0) * av.time_base)), backward=True)
        except Exception:  # noqa: BLE001  (some containers can't seek; decode from the start)
            pass
        prev = None
        for frame in c.decode(vs):
            if frame.time is None:
                continue
            ft = float(frame.time)
            if ft >= t:
                if prev is not None and abs(prev[0] - t) < abs(ft - t):
                    return prev[1].to_ndarray(format="rgb24")
                return frame.to_ndarray(format="rgb24")
            prev = (ft, frame)
        return prev[1].to_ndarray(format="rgb24") if prev else None


def _b64(a: np.ndarray, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def _pct(v):
    return None if v is None else round(float(v) * 100, 1)


_EDGES: dict = {}


def _mesh_edges() -> dict:
    """Flat [a, b, a, b, ...] landmark index pairs for drawing: the full mesh and the lips."""
    if not _EDGES:
        from mediapipe.tasks.python import vision

        c = vision.FaceLandmarksConnections
        for name, conns in (("mesh_edges", c.FACE_LANDMARKS_TESSELATION), ("lip_edges", c.FACE_LANDMARKS_LIPS)):
            pairs = sorted({(min(x.start, x.end), max(x.start, x.end)) for x in conns})
            _EDGES[name] = [i for pr in pairs for i in pr]
    return _EDGES


class Busy(Exception):
    pass


class Session:
    def __init__(self, path: Path, models: Models, language: str | None, workdir: Path,
                 sections: dict | None = None):
        self.path, self.models, self.language, self.workdir = path, models, language, workdir
        self.sections = clean_sections(sections)
        self.lock = threading.RLock()
        self.busy, self.stage, self.progress, self.error = False, "", None, None
        self._parts: dict[str, tuple[str, float | None]] = {}
        self.notes: list[str] = []
        self.rev = {"media": 0, "spec": 0, "words": 0, "faces": 0, "sel": 0}
        self.has_audio = self.has_video = False
        self.duration = 0.0
        self.media_path: Path | None = None
        self.spec, self.spec_dt = None, 0.01
        self.audio_words: list[dict] = []
        self.regions: list[dict] = []
        self.language_found = None
        self.tracks: list[Track] = []
        self.thumbs: dict[int, bytes] = {}
        self.areas: dict[int, tuple] = {}                         # track id -> area it was found in
        self.n_frames, self.width, self.height = 0, 0, 0
        self.faces_done = False
        self.faces_ready = False
        self.user_picked = False
        self.manual: dict[int, dict[int, np.ndarray]] = {}       # id -> {frame: (4, 2)}
        self.keyframes: dict[int, dict[int, np.ndarray]] = {}    # tracked id -> {frame: (4, 2)}
        self.selected: list[int] = []
        self.lip_cache: dict[str, list[dict]] = {}
        self._sel_cache = None
        self.saved: list[str] = []
        self.raw_audio: np.ndarray | None = None
        self.reference: dict | None = None

    # ---------------------------------------------------------------- jobs

    def _start(self, fn, *args):
        with self.lock:
            if self.busy:
                raise Busy(self.stage or "busy")
            self.busy, self.error = True, None

        def run():
            try:
                fn(*args)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.busy, self.stage, self.progress = False, "", None

        threading.Thread(target=run, daemon=True).start()

    def _set(self, stage: str, progress=None):
        with self.lock:
            self._parts.clear()
            self.stage, self.progress = stage, progress

    def _report_part(self, key: str, label: str | None, progress=None):
        """Show one stage, or several stages that are running together."""
        with self.lock:
            if label is None:
                self._parts.pop(key, None)
            else:
                self._parts[key] = (label, progress)
            parts = list(self._parts.values())
            if not parts:
                return
            if len(parts) == 1:
                self.stage, self.progress = parts[0]
                return
            bits, values = [], []
            for name, frac in parts:
                if frac is None:
                    bits.append(name)
                else:
                    bits.append(f"{name} {round(frac * 100)}%")
                    values.append(frac)
            self.stage = " · ".join(bits)
            self.progress = sum(values) / len(values) if values else None

    def _bump(self, key: str):
        with self.lock:
            self.rev[key] += 1

    def analyze(self):
        self._start(self._analyze)

    def _analyze(self):
        p = self.path
        self._set("Opening file")
        self.has_audio, self.has_video = has_audio_stream(p), has_video_stream(p)
        if not (self.has_audio or self.has_video):
            raise ValueError("no sound or picture found in this file")
        audio = None
        if self.has_audio:
            self._set("Loading sound")
            audio = load_audio(p)
            if not len(audio):
                self.has_audio, audio = False, None
            else:
                self.raw_audio = audio
        self.duration = max(video_duration(p) if self.has_video else 0.0, len(audio) / SR if audio is not None else 0.0)
        if self.has_video and self.duration > 0:
            self.n_frames = max(1, int(round(self.duration * FPS)))

        if browser_playable(p):
            self.media_path = p
        else:
            self._set("Making a playable copy", 0.0)
            dst = self.workdir / ("preview.mp4" if self.has_video else "preview.m4a")
            make_preview(p, dst, audio, self.has_video,
                         lambda t: self._set("Making a playable copy", min(1.0, t / max(self.duration, 1e-6))))
            self.media_path = dst
        self._bump("media")

        if audio is not None:
            self._set("Drawing spectrogram")
            self.spec, self.spec_dt = spectrogram(audio)
            self._bump("spec")

        face_thread = None
        face_error: list[BaseException] = []
        if self.has_video:
            def find_faces():
                try:
                    self._track(alongside_sound=audio is not None)
                except BaseException as e:  # noqa: BLE001
                    face_error.append(e)

            face_thread = threading.Thread(target=find_faces, daemon=True)
            face_thread.start()

        if audio is not None:
            info = self._transcribe_sound(audio, p)
            if info.language != "en":
                self.notes.append("Confidence is the recognizer's own word probability. The fitted English scores are not used.")
            extra = getattr(info, "note", "")
            if extra:
                self.notes.append(extra)
        else:
            self.regions = [{"start": 0.0, "end": round(self.duration, 2), "label": "no_audio"}]
            self._bump("words")

        if face_thread is not None:
            face_thread.join()
            if face_error:
                raise face_error[0]

        if self.has_video:
            listed = self._listed()
            if not listed:
                self.notes.append("No face was found in the picture. If you can see one, use Focus on an area "
                                  "and drag a box around the head and shoulders.")
            elif not self._lip_model_ready():
                self.notes.append("Lip-reading model not installed (run tools/setup_models.py); showing sound only.")
            else:
                # Start with the face that is on screen longest (as clearwhisper.py does),
                # plus other pieces that look like the same person; the user can change it.
                if not self.user_picked:
                    self.selected = self._default_selection()
                if len(listed) > len(self.selected):
                    self.notes.append(f"{len(listed)} faces found. The lips shown are from the highlighted one; "
                                      "click another face and press Read lips to change.")
                self._bump("sel")
                if self._lips_allowed():
                    self._read_lips()
                    if self.language_found == "zh":
                        self.notes.append("Chinese lip words are in the Lips row. The transcript keeps the words from the sound.")
                else:
                    self.notes.append("Lip reading is English and Chinese only, so this mouth was not read.")

    def apply_reference(self, path: Path, kind: str):
        self._start(self._apply_reference, Path(path).expanduser(), kind)

    def clear_reference(self):
        self._start(self._clear_reference)

    def _apply_reference(self, path: Path, kind: str):
        if kind not in ("music", "noise"):
            raise ValueError("choose background music or a noise reference")
        if self.raw_audio is None:
            raise ValueError("this file has no sound to cancel against")
        from .reference import apply_reference

        self._set("Lining up the reference")
        cleaned, info = apply_reference(self.raw_audio, path, kind=kind)
        self.reference = info
        self._retranscribe(cleaned if info["used"] else self.raw_audio, info["reason"])

    def _clear_reference(self):
        if self.raw_audio is None:
            raise ValueError("this file has no sound")
        self.reference = None
        self._retranscribe(self.raw_audio, "Using the original sound.")

    def _retranscribe(self, audio: np.ndarray, note: str):
        self._set("Drawing spectrogram")
        self.spec, self.spec_dt = spectrogram(audio)
        self._bump("spec")
        self.audio_words, self.regions = [], []
        self._bump("words")
        self._transcribe_sound(audio, self.path)
        self.notes = [n for n in self.notes if not n.startswith((
            "Cancelled the ", "The reference ", "Cancelling the ", "Using the original sound."))]
        self.notes.append(note)
        self._bump("words")

    def _transcribe_sound(self, audio: np.ndarray, path: Path):
        """Transcribe the sound. A section length publishes each finished stretch."""
        duration = len(audio) / SR
        spans = section_spans(duration, self.sections["sound"])
        words: list[dict] = []
        regions: list[dict] = []
        info = None
        language = self.language
        n = len(spans)
        for i, (start, end) in enumerate(spans):
            last = i == n - 1
            label = "Transcribing sound" if n == 1 else f"Transcribing sound {clock(start)}–{clock(end)}"
            self._report_part("sound", label, i / n)
            overlap = SOUND_OVERLAP if n > 1 else 0.0
            a0 = max(0.0, start - overlap)
            a1 = min(duration, end + (0.0 if last else overlap))
            piece = audio[int(round(a0 * SR)):int(round(a1 * SR))]

            def progress(frac, i=i, n=n, label=label):
                self._report_part("sound", label, (i + max(0.0, min(1.0, float(frac)))) / n)

            part_words, part_regions, info, _ = audio_path(
                path, self.models, language, audio=piece, progress=progress)
            if language is None and info is not None:
                language = info.language
            part_words = offset_times(part_words, a0)
            part_regions = offset_times(part_regions, a0)
            if n > 1:
                part_words = [w for w in part_words if word_in_span(w, start, end, last)]
                part_regions = clip_regions(part_regions, start, duration if last else end)
            words.extend(part_words)
            regions.extend(part_regions)
            self.audio_words = list(words)
            self.regions = merge_regions(regions)
            if info is not None:
                self.language_found = info.language if language is None else language
            self._bump("words")
        self._report_part("sound", None)
        if info is None:
            raise ValueError("no sound to transcribe")
        if language is not None:
            info.language = language
            self.language_found = language
        return info

    def _track_pass(self, stage: str, box: tuple[int, int, int, int] | None = None, report=None,
                    section_s: float = 0, on_prefix=None):
        """Run the face tracker over the file, on the whole picture or on one area of
        it (x0, y0, x1, y1). Returns (tracks with ids 0.., thumbnails by id, frame count).
        Track coordinates are always in whole-picture pixels.
        on_prefix, if given, is called after each section_s seconds of footage."""
        import cv2

        report = report or self._set
        report(stage, 0.0)
        tracker = FaceTracker(4)
        tracks: list[Track] = []
        thumbs: dict[int, bytes] = {}
        best_area: dict[int, float] = {}
        off = np.array([box[0], box[1]], dtype=float) if box else np.zeros(2)
        n = 0
        next_at = float(section_s) if section_s else 0.0
        try:
            for i, (t, rgb) in enumerate(prefetch_frames(self.path)):
                n = i + 1
                if i == 0 and not self.width:
                    self.height, self.width = rgb.shape[:2]
                view = np.ascontiguousarray(rgb[box[1]:box[3], box[0]:box[2]]) if box else rgb
                dets = [(p4 + off, gap, (b[0] + off[0], b[1] + off[1], b[2] + off[0], b[3] + off[1]), mesh + off)
                        for p4, gap, b, mesh in tracker.faces(view, t)]
                for tr in assign_detections(tracks, dets, i, FPS, keep_mesh=True):
                    x0, y0, x1, y1 = tr.boxes[-1]
                    area = (x1 - x0) * (y1 - y0)
                    if area > 1.3 * best_area.get(tr.id, 0.0):
                        m = 0.25 * max(x1 - x0, y1 - y0)
                        a, b = max(0, int(y0 - m)), max(0, int(x0 - m))
                        patch = rgb[a:int(y1 + m), b:int(x1 + m)]
                        if patch.size:
                            s = 96 / max(patch.shape[:2])
                            patch = cv2.resize(patch, (max(1, int(patch.shape[1] * s)), max(1, int(patch.shape[0] * s))))
                            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))
                            if ok:
                                thumbs[tr.id] = buf.tobytes()
                                best_area[tr.id] = area
                if i % 10 == 0:
                    shown = stage if not section_s else f"{stage} {clock(t)}"
                    report(shown, min(1.0, (t / self.duration) if self.duration else 0.0))
                if on_prefix and section_s and t + 1e-6 >= next_at:
                    on_prefix(tracks, thumbs, n)
                    next_at += float(section_s)
        finally:
            tracker.close()
        return tracks, thumbs, n

    def _copy_tracks(self, tracks: list[Track]) -> list[Track]:
        copies = []
        for tr in tracks:
            copies.append(Track(
                id=tr.id, frames=list(tr.frames),
                points4=[p.copy() for p in tr.points4],
                mouth_open=list(tr.mouth_open),
                boxes=list(tr.boxes),
                mesh=[m.copy() for m in tr.mesh]))
        return copies

    def _store_faces(self, tracks: list[Track], thumbs: dict[int, bytes], n: int, done: bool):
        with self.lock:
            self.tracks = self._copy_tracks(tracks)
            self.thumbs = dict(thumbs)
            self.n_frames = max(n, self.n_frames if not done else n)
            if done:
                self.n_frames = n
            self.faces_ready = True
            self.faces_done = done
            self._sel_cache = None
            if not self.user_picked:
                listed = self._listed()
                self.selected = self._default_selection() if listed else []
        self._bump("faces")
        self._bump("sel")

    def _track(self, alongside_sound: bool = False):
        report = (lambda stage, progress=None: self._report_part("faces", stage, progress)) if alongside_sound else None
        section = self.sections["faces"]

        def publish(tracks, thumbs, n):
            self._store_faces(tracks, thumbs, n, done=False)

        tracks, thumbs, n = self._track_pass(
            "Finding faces", report=report, section_s=section, on_prefix=publish if section else None)
        if alongside_sound:
            self._report_part("faces", None)
        self._store_faces(tracks, thumbs, n, done=True)

    def focus(self, x0: float, y0: float, x1: float, y1: float):
        """Look for faces again inside one area of the picture. The tracker shrinks
        whatever it is given to a small fixed size, so a face that is a small part of
        the whole picture is often missed; given just the area around it, it is found."""
        if not self.faces_done:
            raise ValueError("still finding faces")
        x0, x1 = sorted((float(x0), float(x1)))
        y0, y1 = sorted((float(y0), float(y1)))
        mx, my = FOCUS_MARGIN * (x1 - x0), FOCUS_MARGIN * (y1 - y0)   # the tracker needs some surroundings
        box = (max(0, int(x0 - mx)), max(0, int(y0 - my)),
               min(self.width, int(np.ceil(x1 + mx))), min(self.height, int(np.ceil(y1 + my))))
        if box[2] - box[0] < FOCUS_MIN or box[3] - box[1] < FOCUS_MIN:
            raise ValueError("that area is too small: drag a box around the head and shoulders")
        self._start(self._focus, box)

    def _focus(self, box):
        tracks, thumbs, _ = self._track_pass("Finding faces in the chosen area", box)
        with self.lock:
            base = max([t.id for t in self.tracks], default=-1) + 1
            new = []
            found = [t for t in tracks if len(t.frames) >= MIN_TRACK]
            # A small face is lost and re-found many times; list the pieces of one face as one face.
            while found:
                ids = set(self._default_selection(found))
                parts = sorted((t for t in found if t.id in ids), key=lambda t: t.frames[0])
                found = [t for t in found if t.id not in ids]
                order = sorted((f, k, j) for k, t in enumerate(parts) for j, f in enumerate(t.frames))
                one = Track(id=base + len(new))
                for f, k, j in order:
                    one.frames.append(f)
                    one.points4.append(parts[k].points4[j])
                    one.mouth_open.append(parts[k].mouth_open[j])
                    one.boxes.append(parts[k].boxes[j])
                    one.mesh.append(parts[k].mesh[j])
                thumb = next((thumbs[t.id] for t in sorted(parts, key=lambda t: -len(t.frames)) if t.id in thumbs), None)
                if thumb:
                    self.thumbs[one.id] = thumb
                self.areas[one.id] = box
                new.append(one)
            self.tracks.extend(new)
            self._sel_cache = None
            self.notes = [x for x in self.notes if not x.startswith(("No face was found", "No face found in the chosen"))]
            if not new:
                self.notes.append("No face found in the chosen area. Try a box that takes in the head and "
                                  "shoulders, or add the face by hand.")
            else:
                self.selected = [max(new, key=lambda t: len(t.frames)).id]
            for k in ("faces", "sel", "words"):
                self.rev[k] += 1
        if new and self._lip_model_ready() and self._lips_allowed() and self._selection()["segments"]:
            self._read_lips()

    def _lip_model_ready(self) -> bool:
        if self.language_found == "zh":
            from .vsr_zh import available
            return available()
        return LIP_MODEL.exists()

    def _lips_allowed(self) -> bool:
        """English and Chinese each have a lip reader. A silent picture has no language yet, so the English reader can still run."""
        if self.language_found == "zh":
            return self._lip_model_ready()
        return self.language_found in (None, "en") and LIP_MODEL.exists()

    def read_lips(self):
        if not self.faces_done:
            raise ValueError("faces haven't been found yet")
        if not self._lip_model_ready():
            raise ValueError("lip-reading model not installed (run tools/setup_models.py)")
        if not self.selected:
            raise ValueError("pick a face first")
        if not self._lips_allowed():
            raise ValueError("lip reading is English and Chinese only")
        self._start(self._read_lips)

    def _read_lips(self):
        from .vsr import split_windows, vsr_word_features

        with self.lock:
            sel = self._selection()
            key = sel["key"]
        segs = sel["segments"]
        if not segs:
            raise ValueError("the picked face is on screen too briefly to lip-read")
        pts, seen, owner, mopen = sel["pts"], sel["seen"], sel["owner"], sel["mouth_open"]
        ref = stable_reference()
        crops = [np.zeros((b - a, 96, 96), dtype=np.uint8) for a, b in segs]
        last, k = segs[-1][1], 0
        self._set("Cropping the mouth", 0.0)
        workers = max(1, min(4, os.cpu_count() or 1))

        def crop_one(seg_i, frame_i, rgb):
            a, b = segs[seg_i]
            M, sm = crop_transform(pts[a:b], frame_i - a, ref)
            if M is not None:
                crops[seg_i][frame_i - a] = crop_frame(rgb, M, sm)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = []
            for i, (_, rgb) in enumerate(prefetch_frames(self.path)):
                if i >= last:
                    break
                while k < len(segs) and i >= segs[k][1]:
                    k += 1
                if k < len(segs) and segs[k][0] <= i:
                    pending.append(pool.submit(crop_one, k, i, rgb))
                if len(pending) >= workers * 3:
                    pending.pop(0).result()
                if i % 10 == 0:
                    self._set("Cropping the mouth", i / last)
            for fut in pending:
                fut.result()

        self._set("Reading lips", 0.0)
        chinese = self.language_found == "zh"
        reader = self.models.zh_lip_reader() if chinese else self.models.lip_reader()
        cm = None if chinese else self.models.lip_conf()
        total = sum(b - a for a, b in segs)
        done, out = 0, []
        lip_section = self.sections["lips"]
        next_lip = float(lip_section) if lip_section else 0.0
        for (a, b), c in zip(segs, crops):
            n = b - a
            idx = np.flatnonzero(~np.isnan(mopen[a:b]))
            if len(idx):
                motion = speaking_score(Track(id=-1, frames=idx.tolist(), mouth_open=mopen[a:b][idx].tolist()), n)
            else:
                motion = np.full(n, np.nan)
            words = []
            for w_i, (x, y) in enumerate(split_windows(n, motion)):
                for w in reader.recognise(c[x:y], t0=x / FPS):
                    w["window"] = w_i
                    words.append(w)
                done += y - x
                reached = (a + y) / FPS
                label = "Reading lips" if not lip_section else f"Reading lips {clock(reached)}"
                self._set(label, done / total)
            if words:
                feats = vsr_word_features(words, seen[a:b], motion)
                probs = cm.predict(feats) if cm else [w["p_dec_mean"] for w in words]
                for w, q in zip(words, probs):
                    s, e = float(w["start"]) + a / FPS, float(w["end"]) + a / FPS
                    f = min(self.n_frames - 1, int(round((s + e) / 2 * FPS)))
                    rec = {"word": w["word"], "start": s, "end": e, "confidence": float(q),
                           "confidence_raw": float(w["p_dec_mean"]), "source": "lips"}
                    if owner[f] >= 0:
                        rec["face_track"] = int(owner[f])
                    out.append(rec)
            if lip_section and b / FPS + 1e-6 >= next_lip:
                with self.lock:
                    self.lip_cache[key] = list(out)
                self._bump("words")
                self._bump("sel")
                while next_lip <= b / FPS + 1e-6:
                    next_lip += float(lip_section)
        with self.lock:
            self.lip_cache[key] = out
        self._bump("words")
        self._bump("sel")

    # ---------------------------------------------------------------- faces and selection

    def _listed(self) -> list[Track]:
        return [t for t in self.tracks if len(t.frames) >= MIN_TRACK]

    def _default_selection(self, among: list[Track] | None = None) -> list[int]:
        """The face on screen longest, plus tracks that never overlap it in time and sit
        in about the same place at about the same size (the tracker lost and re-found it)."""
        listed = self._listed() if among is None else among
        if not listed:
            return []

        def where(t: Track):
            b = np.array(t.boxes)
            return (b[:, 0] + b[:, 2]).mean() / 2, (b[:, 1] + b[:, 3]).mean() / 2, (b[:, 2] - b[:, 0]).mean()

        main = max(listed, key=lambda t: len(t.frames))
        mx, my, mw = where(main)
        chosen, used = [main], set(main.frames)
        for t in sorted((t for t in listed if t is not main), key=lambda t: -len(t.frames)):
            x, y, w = where(t)
            if used.isdisjoint(t.frames) and np.hypot(x - mx, y - my) < mw and 0.5 < w / mw < 2.0:
                chosen.append(t)
                used.update(t.frames)
        return [t.id for t in sorted(chosen, key=lambda t: t.frames[0])]

    def _track_by_id(self, tid: int) -> Track | None:
        return next((t for t in self.tracks if t.id == tid), None)

    def _track_points(self, tid: int):
        """(frames, points (k, 4, 2), mouth opening (k,)) for one face, corrections applied."""
        n = self.n_frames
        if tid in self.manual:
            kf = self.manual[tid]
            fs = np.array(sorted(kf))
            frames = np.arange(n) if len(fs) == 1 else np.arange(fs[0], fs[-1] + 1)
            stack = np.stack([kf[int(f)] for f in fs])
            pts = np.empty((len(frames), 4, 2))
            for j in range(4):
                for d in range(2):
                    pts[:, j, d] = np.interp(frames, fs, stack[:, j, d])
            return frames, pts, np.full(len(frames), np.nan)
        tr = self._track_by_id(tid)
        if tr is None or not tr.frames:
            return np.array([], dtype=int), np.empty((0, 4, 2)), np.array([])
        frames = np.array(tr.frames)
        pts = np.stack(tr.points4).astype(float)
        kf = self.keyframes.get(tid)
        if kf:
            fs = np.array(sorted(kf))
            delta = np.empty((len(fs), 4, 2))
            for j in range(4):
                for d in range(2):
                    base = np.interp(fs, frames, pts[:, j, d])
                    delta[:, j, d] = np.array([kf[int(f)][j, d] for f in fs]) - base
            xs = np.concatenate([[fs[0] - FADE], fs, [fs[-1] + FADE]])
            pts = pts.copy()
            for j in range(4):
                for d in range(2):
                    ys = np.concatenate([[0.0], delta[:, j, d], [0.0]])
                    pts[:, j, d] += np.interp(frames, xs, ys)
        return frames, pts, np.array(tr.mouth_open)

    def _key(self) -> str:
        ids = [i for i in self.selected]
        adj = {}
        for i in ids:
            kf = self.manual.get(i) or self.keyframes.get(i) or {}
            adj[str(i)] = {str(f): np.round(p, 1).tolist() for f, p in sorted(kf.items())}
        return json.dumps([ids, adj], sort_keys=True)

    def _selection(self) -> dict:
        """Per-frame points, crop outline and owner for the picked face(s)."""
        key = self._key()
        if self._sel_cache and self._sel_cache["key"] == key:
            return self._sel_cache
        n = self.n_frames
        pts = np.full((n, 4, 2), np.nan)
        owner = np.full(n, -1, dtype=np.int16)
        mopen = np.full(n, np.nan)
        for tid in self.selected:
            frames, p, mo = self._track_points(tid)
            if not len(frames):
                continue
            free = owner[frames] < 0
            f = frames[free]
            pts[f], owner[f], mopen[f] = p[free], tid, mo[free]
        seen = owner >= 0
        idx = np.flatnonzero(seen)
        segs = []
        if len(idx):
            cuts = np.flatnonzero(np.diff(idx) > GAP)
            starts = np.concatenate([[0], cuts + 1])
            ends = np.concatenate([cuts, [len(idx) - 1]])
            for s, e in zip(starts, ends):
                a, b = int(idx[s]), int(idx[e]) + 1
                if e - s + 1 >= MIN_STRETCH:
                    segs.append((a, b))
                    sub = idx[s:e + 1]
                    if len(sub) < b - a:  # bridge short gaps
                        for j in range(4):
                            for d in range(2):
                                pts[a:b, j, d] = np.interp(np.arange(a, b), sub, pts[sub, j, d])
                else:
                    pts[a:b] = np.nan
        quads = np.full((n, 4, 2), np.nan)
        ref = stable_reference()
        for a, b in segs:
            seg = pts[a:b]
            for i in range(b - a):
                M, sm = crop_transform(seg, i, ref)
                if M is not None:
                    quads[a + i] = crop_quad(M, sm)
        inside = np.zeros(n, dtype=bool)
        for a, b in segs:
            inside[a:b] = True
        pts[~inside] = np.nan
        self._sel_cache = {"key": key, "pts": pts, "quads": quads, "owner": owner, "seen": seen,
                           "mouth_open": mopen, "segments": segs}
        return self._sel_cache

    def select(self, ids: list[int]):
        with self.lock:
            valid = {t.id for t in self._listed()} | set(self.manual)
            self.selected = [int(i) for i in dict.fromkeys(ids) if int(i) in valid]
            self.user_picked = True
            self.rev["sel"] += 1
            self.rev["words"] += 1

    def set_keyframe(self, tid: int, frame: int, pts):
        """pts: 4 [x, y] pairs, or None to remove the keyframe."""
        with self.lock:
            store = self.manual[tid] if tid in self.manual else self.keyframes.setdefault(tid, {})
            if pts is None:
                store.pop(frame, None)
                if tid in self.manual and not store:   # a manual face with no points left is gone
                    self.delete_manual(tid)
                    return
            else:
                arr = np.array(pts, dtype=float).reshape(4, 2)
                if not np.all(np.isfinite(arr)):
                    raise ValueError("bad points")
                store[int(frame)] = arr
            self.rev["sel"] += 1
            self.rev["words"] += 1

    def clear_keyframes(self, tid: int):
        with self.lock:
            if tid in self.manual:
                self.delete_manual(tid)
                return
            self.keyframes.pop(tid, None)
            self.rev["sel"] += 1
            self.rev["words"] += 1

    def add_manual(self, frame: int, x: float, y: float) -> int:
        """A face the tracker missed, with its mouth at (x, y) on this frame."""
        with self.lock:
            if not self.faces_done:
                raise ValueError("still finding faces")
            ref = stable_reference()
            eye = [np.linalg.norm(t.points4[len(t.points4) // 2][0] - t.points4[len(t.points4) // 2][1])
                   for t in self._listed()]
            target = float(np.median(eye)) if eye else 0.08 * self.width
            s = target / np.linalg.norm(ref[0] - ref[1])
            pts = (ref - ref[3]) * s + np.array([x, y])
            tid = max([MANUAL_BASE - 1, *self.manual]) + 1
            self.manual[tid] = {int(frame): pts}
            self.selected = [tid]
            for k in ("faces", "sel", "words"):
                self.rev[k] += 1
            return tid

    def delete_manual(self, tid: int):
        with self.lock:
            self.manual.pop(tid, None)
            self.selected = [i for i in self.selected if i != tid]
            for k in ("faces", "sel", "words"):
                self.rev[k] += 1

    # ---------------------------------------------------------------- what the window reads

    def state(self) -> dict:
        with self.lock:
            return {"file": str(self.path), "name": self.path.name, "busy": self.busy, "stage": self.stage,
                    "progress": self.progress, "error": self.error, "notes": list(self.notes),
                    "rev": dict(self.rev), "duration": self.duration, "has_audio": self.has_audio,
                    "has_video": self.has_video, "faces_done": self.faces_done,
                    "faces_ready": self.faces_ready,
                    "lips_available": self._lip_model_ready(), "language": self.language_found,
                    "saved": list(self.saved), "reference": dict(self.reference) if self.reference else None,
                    "sections": dict(self.sections)}

    def faces_payload(self) -> dict:
        with self.lock:
            faces = []
            for t in self._listed():
                width = float(np.median([b[2] - b[0] for b in t.boxes]))
                faces.append({"id": t.id, "kind": "tracked", "first": t.frames[0], "last": t.frames[-1],
                              "count": len(t.frames), "thumb": t.id in self.thumbs, "width": round(width),
                              "small": width < SMALL_FACE_PX,
                              "area": list(self.areas[t.id]) if t.id in self.areas else None})
            for tid, kf in sorted(self.manual.items()):
                fs = sorted(kf)
                first, last = (0, self.n_frames - 1) if len(fs) == 1 else (fs[0], fs[-1])
                faces.append({"id": tid, "kind": "manual", "first": first, "last": last,
                              "count": last - first + 1, "thumb": False})
            return {"faces": faces, "n_frames": self.n_frames, "fps": FPS, "width": self.width,
                    "height": self.height, "mesh_scale": MESH_SCALE, **_mesh_edges()}

    def mesh_bytes(self, tid: int) -> bytes:
        t = self._track_by_id(tid)
        if t is None or not t.mesh:
            return np.zeros(1, dtype=np.int32).tobytes()
        k = len(t.mesh)
        return (np.array([k], dtype=np.int32).tobytes() + np.array(t.frames, dtype=np.int32).tobytes()
                + np.stack(t.mesh).astype(np.int16).tobytes())

    def selection_payload(self) -> dict:
        with self.lock:
            if not self.faces_done and not self.faces_ready:
                return {"ids": [], "n": 0}
            sel = self._selection()
            kfs = {}
            for tid in self.selected:
                kf = self.manual.get(tid) or self.keyframes.get(tid) or {}
                kfs[str(tid)] = sorted(kf)
            return {"ids": list(self.selected), "n": self.n_frames,
                    "pts": _b64(sel["pts"], np.float32), "quads": _b64(sel["quads"], np.float32),
                    "owner": _b64(sel["owner"], np.int16), "segments": [list(s) for s in sel["segments"]],
                    "keyframes": kfs, "lips_read": sel["key"] in self.lip_cache}

    def _lip_words(self) -> list[dict] | None:
        ready = self.faces_done or self.faces_ready
        return self.lip_cache.get(self._key()) if (ready and self.selected) else None

    def combined(self):
        """(words, mismatches) for the current selection."""
        lips = self._lip_words()
        # Chinese lip words stay in the Lips row. Mixing them into the sound
        # transcript would replace usable Chinese with a much weaker reading.
        if self.language_found == "zh":
            if lips and not self.audio_words:
                return lips, []
            return self.audio_words, []
        if lips and self.audio_words:
            from .fusion import fuse
            words, mismatches = fuse(self.audio_words, lips, self.regions)
            from .choose import choose
            return choose(words, lips), mismatches
        return (lips if (lips and not self.audio_words) else self.audio_words), []

    def words_payload(self) -> dict:
        def view(ws):
            return [{"w": w["word"], "s": round(w["start"], 3), "e": round(w["end"], 3),
                     "c": _pct(w["confidence"]), "src": w["source"], "ca": _pct(w.get("confidence_audio")),
                     "cl": _pct(w.get("confidence_lips")), "face": w.get("face_track")} for w in ws]

        with self.lock:
            lips = self._lip_words()
            words, mism = self.combined()
            return {"audio": view(self.audio_words), "lips": view(lips or []), "lips_read": lips is not None,
                    "combined": view(words), "regions": self.regions,
                    "mismatches": [{"start": m["start"], "end": m["end"], "agreement": _pct(m["agreement"])}
                                   for m in mism]}

    def crop_png(self, frame: int) -> bytes | None:
        """The mouth patch the lip reader would get for this frame, as it stands now."""
        import cv2

        with self.lock:
            if (not self.faces_done and not self.faces_ready) or not self.selected:
                return None
            sel = self._selection()
            seg = next(((a, b) for a, b in sel["segments"] if a <= frame < b), None)
            if seg is None:
                return None
            a, b = seg
            M, sm = crop_transform(sel["pts"][a:b], frame - a, stable_reference())
        if M is None:
            return None
        rgb = grab_frame(self.path, frame / FPS)
        if rgb is None:
            return None
        ok, buf = cv2.imencode(".png", crop_frame(rgb, M, sm))
        return buf.tobytes() if ok else None

    def save(self, overwrite: bool = False) -> list[str]:
        """Write transcript, word list and quality file next to the video. Raises
        FileExistsError (args: the paths) rather than replace files this window didn't write."""
        from .outputs import WRITERS, write_all

        with self.lock:
            words, mism = self.combined()
            clash = [str(self.path.parent / f"{self.path.stem}{WRITERS[f]}") for f in ("txt", "jsonl", "quality")]
            clash = [c for c in clash if Path(c).exists() and c not in self.saved]
            if clash and not overwrite:
                raise FileExistsError(*clash)
            paths = write_all(self.path.parent, self.path.stem, ["txt", "jsonl", "quality"], words, self.regions, mism)
            self.saved = [str(p) for p in paths]
            return self.saved
