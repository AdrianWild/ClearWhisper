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
The overlay bridges gaps of up to GAP frames so the mouth outline stays visible.
Lip reading uses only the frames where the face was actually seen. A face
narrower than READ_FACE_PX is not lip-read.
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
from .face import (FPS, MESH_SCALE, READ_FACE_PX, CropFaceFinder, FaceTracker, Track, assign_detections,
                   crop_frame, crop_quad, crop_transform, detect_faces, face_width, read_frames,
                   speaking_score, stable_reference)
from .frames import FrameStore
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


def prefetch_frames(path, fps: float = FPS, ahead: int = 8, frames=None):
    """Decode frames on a worker thread so tracking or cropping can use the previous frame.

    Yields the same (time, rgb) pairs as face.read_frames. Pass `frames` to read an
    already decoded sequence instead of opening the file again. The queue holds at
    most `ahead` frames, so a slow consumer does not keep the whole video in memory.
    """
    pending: queue.Queue = queue.Queue(maxsize=ahead)
    failure: list[BaseException] = []

    def run():
        try:
            source = frames if frames is not None else read_frames(path, fps)
            for item in source:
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
    """True when a current browser can play this file without a temporary copy."""
    import av

    ext = path.suffix.lower()
    with av.open(str(path)) as c:
        v = [s.codec_context.name for s in _picture_streams(c)]
        a = [s.codec_context.name for s in c.streams if s.type == "audio"]
    if v:
        return (ext in PLAYABLE_VIDEO and v[0] in ("h264", "vp8", "vp9", "av1")
                and (not a or a[0] in ("aac", "mp3", "opus", "vorbis")))
    return bool(a) and a[0] in PLAYABLE_AUDIO.get(ext, ())


def make_preview(src: Path, dst: Path, audio: np.ndarray | None, has_video: bool, progress=None, frames=None):
    """A copy any browser can play: H.264 at 25 fps (the same frames the analysis sees)
    plus 16 kHz mono AAC. Pass `frames` to encode an already decoded sequence."""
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
            source = frames if frames is not None else read_frames(src)
            for i, (t, rgb) in enumerate(source):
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


def _b64(array: np.ndarray, dtype) -> str:
    """Pack a numeric array as base64 so the review page can rebuild it."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def _pct(value):
    """Turn a 0..1 confidence into a percentage, or leave a missing value as None."""
    return None if value is None else round(float(value) * 100, 1)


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


class Stopped(BaseException):
    """Raised inside an assessment after the review window asks it to stop."""


class _FaceScan:
    """One face-tracking pass. Chunked assessment keeps this open between stretches."""

    def __init__(self, box: tuple[int, int, int, int] | None = None):
        self.box = box
        self.tracker = FaceTracker(4)
        # A user focus area is already a crop. The automatic small-face search is for the whole picture.
        self.crops = None if box else CropFaceFinder()
        self.tracks: list[Track] = []
        self.thumbs: dict[int, bytes] = {}
        self.best_area: dict[int, float] = {}
        # Detections from a cropped area are shifted back into whole-picture pixels.
        self.crop_offset = np.array([box[0], box[1]], dtype=float) if box else np.zeros(2)
        self.frame_count = 0
        self.held = None
        self.frames = None
        self.exhausted = False
        self.closed = False


class Session:
    """One opened file. The review server polls `state()` and reads the payloads below.

    `rev` counts how many times each kind of result has changed: media, spectrogram,
    words, faces, and the current lip selection. The page reloads only the parts
    whose count moved. Long jobs set `busy` and run on a worker thread.
    """

    def __init__(self, path: Path, models: Models, language: str | None, workdir: Path,
                 sections: dict | None = None):
        self.path, self.models, self.language, self.workdir = path, models, language, workdir
        self.sections = clean_sections(sections)
        self.lock = threading.RLock()
        self.busy, self.stage, self.progress, self.error = False, "", None, None
        self.stopped = False
        self._parts: dict[str, tuple[str, float | None]] = {}
        self.notes: list[str] = []
        # Revision counters the review page polls. A higher number means reload that part.
        self.rev = {"media": 0, "spec": 0, "words": 0, "faces": 0, "sel": 0}
        self.has_audio = self.has_video = False
        self.duration = 0.0
        self.media_path: Path | None = None
        self.spec, self.spec_dt = None, 0.01
        self.audio_words: list[dict] = []
        self.english: list[dict] = []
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
        self.frame_store: FrameStore | None = None
        # True while a chunked assessment is still writing the frame copy.
        # Later steps may read the frames already stored.
        self._frame_copy_open = False
        self.face_speakers: dict[int, str] = {}   # track id -> speaker label, after voices are matched
        self.speaker_words: dict[str, int] = {}
        self.speakers_pinned = False
        self.sound_audio: np.ndarray | None = None  # the waveform the current words were read from

    def _section_length(self) -> int:
        """Shared Advanced length in seconds. 0 means the whole file."""
        return int(self.sections.get("length", 0))

    def _do_sound(self) -> bool:
        """True when this assessment should transcribe the sound."""
        return bool(self.sections.get("sound", True))

    def _do_faces(self) -> bool:
        """True when this assessment should find faces."""
        return bool(self.sections.get("faces", True))

    def _do_lips(self) -> bool:
        """True when this assessment should read lips. Lip reading needs faces."""
        return self._do_faces() and bool(self.sections.get("lips", True))

    def _do_translate(self) -> bool:
        """True when this assessment should translate the sound transcript into English."""
        return self._do_sound() and bool(self.sections.get("translate", True))

    def _skip_sound(self, audio):
        """Leave the recording playable and skip transcription."""
        self.language_found = self.language
        self.audio_words = []
        self.english = []
        if audio is None:
            self.regions = [{"start": 0.0, "end": round(self.duration, 2), "label": "no_audio"}]
        else:
            self.regions = []
            self.notes.append("Sound transcription is off for this assessment.")
        self._bump("words")

    def _skip_faces(self):
        """Mark face finding finished without looking for faces."""
        self.faces_done = True
        self.faces_ready = False
        self.notes.append("Face finding is off for this assessment.")
        self._bump("faces")
        self._bump("sel")

    # ---------------------------------------------------------------- jobs

    def _start(self, fn, *args):
        """Run one long job on a worker thread. A second job is refused while busy."""
        with self.lock:
            if self.busy:
                raise Busy(self.stage or "busy")
            self.busy, self.error = True, None

        def run():
            try:
                fn(*args)
            except Stopped:
                pass
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.busy, self.stage, self.progress = False, "", None

        threading.Thread(target=run, daemon=True).start()

    def request_stop(self):
        """Ask the running assessment to stop at the next safe point."""
        self.stopped = True
        if self.busy:
            self._set("Stopping the current assessment")

    def _check_stop(self):
        """Leave the assessment when the review window has asked it to stop."""
        if self.stopped:
            raise Stopped()

    def _set(self, stage: str, progress=None):
        """Show one stage on the review window and clear any stages that were running together."""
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
        """Tell the review page that this part of the result has changed."""
        with self.lock:
            self.rev[key] += 1

    def analyze(self):
        """Open the file, transcribe the sound, find faces, and read lips when that is allowed."""
        self._start(self._analyze)

    def _analyze(self):
        """Steps: probe the file, load sound, publish a playable copy, draw the
        spectrogram, then assess the footage.

        Whole file finds faces while the sound is transcribed, then translates
        the transcript into English, then reads lips. A shared section length
        finishes sound, English, faces, and lips on each stretch before the
        next stretch starts. Translation reads the sound words. Faces and lips
        keep the spoken language.
        """
        media_path = self.path
        self._check_stop()
        self._set("Opening file")
        self.has_audio, self.has_video = has_audio_stream(media_path), has_video_stream(media_path)
        if not (self.has_audio or self.has_video):
            raise ValueError("no sound or picture found in this file")
        audio = None
        if self.has_audio:
            self._set("Loading sound")
            audio = load_audio(media_path)
            if not len(audio):
                self.has_audio, audio = False, None
            else:
                self.raw_audio = audio
                self.sound_audio = audio
        self.duration = max(video_duration(media_path) if self.has_video else 0.0,
                            len(audio) / SR if audio is not None else 0.0)
        sound_on = self._do_sound() and audio is not None
        faces_on = self._do_faces() and self.has_video
        if not sound_on and not faces_on:
            raise ValueError("turn on sound or faces for this file")
        if not self._do_sound():
            # Lip reading uses the language chosen for the file when sound is not transcribed.
            self.language_found = self.language
        if self.has_video and self.duration > 0:
            self.n_frames = max(1, int(round(self.duration * FPS)))
            self.frame_store = FrameStore(self.workdir)

        spec_thread = None
        spec_error: list[BaseException] = []
        if audio is not None:
            def draw_spectrogram():
                try:
                    spec, spec_dt = spectrogram(audio)
                    with self.lock:
                        self.spec, self.spec_dt = spec, spec_dt
                    self._bump("spec")
                except BaseException as e:  # noqa: BLE001
                    spec_error.append(e)

            spec_thread = threading.Thread(target=draw_spectrogram, daemon=True)
            spec_thread.start()

        # The analysis always reads the original file. The playable copy is only for the browser.
        if browser_playable(media_path):
            self.media_path = media_path
        else:
            self._set("Making a playable copy", 0.0)
            preview_path = self.workdir / ("preview.mp4" if self.has_video else "preview.m4a")
            preview_frames = self._iter_frames() if self.has_video else None
            def preview_progress(seconds):
                self._check_stop()
                self._set("Making a playable copy", min(1.0, seconds / max(self.duration, 1e-6)))

            make_preview(media_path, preview_path, audio, self.has_video,
                         preview_progress, frames=preview_frames)
            self.media_path = preview_path
        self._bump("media")

        self._check_stop()
        if self._section_length():
            self._analyze_chunks(audio, media_path, spec_thread, spec_error)
            return

        face_thread = None
        face_error: list[BaseException] = []
        if faces_on:
            def find_faces():
                try:
                    self._track(alongside_sound=sound_on)
                except BaseException as e:  # noqa: BLE001
                    face_error.append(e)

            face_thread = threading.Thread(target=find_faces, daemon=True)
            face_thread.start()

        try:
            if sound_on:
                info = self._transcribe_sound(audio, media_path)
                if info.language != "en":
                    self.notes.append("Confidence is the recognizer's own word probability. The fitted English scores are not used.")
                elif self.models.whisper_size != "small":
                    self.notes.append("Confidence for this Whisper size is the model's own word probability.")
                extra = getattr(info, "note", "")
                if extra:
                    self.notes.append(extra)
            else:
                self._skip_sound(audio)
        finally:
            # A stop during sound still waits for face finding, so the next assessment
            # does not share the tracker or the models with this one.
            if face_thread is not None:
                face_thread.join()
            if spec_thread is not None:
                spec_thread.join()
        if face_error:
            raise face_error[0]
        self._check_stop()
        if spec_error:
            raise spec_error[0]

        if faces_on:
            if audio is not None and self.audio_words:
                self._pin_speakers(audio)
            listed = self._listed()
            if not listed:
                self.notes.append("No face was found in the picture. If you can see one, use Focus on an area "
                                  "and drag a box around the head and shoulders.")
            elif not self._lip_model_ready():
                self.notes.append("Lip-reading model not installed (run tools/setup_models.py); showing sound only.")
            else:
                # Start with the face linked to the main voice, or the face on screen longest.
                # The user can change it.
                if not self.user_picked:
                    self.selected = self._default_selection()
                if len(listed) > len(self.selected):
                    self.notes.append(f"{len(listed)} faces found. The lips shown are from the highlighted one; "
                                      "click another face and press Read lips to change.")
                if self._voices_match_faces() and len(listed) > len(self.face_speakers):
                    self.notes.append("A face that was not talking stays in the list. Click it and press Read lips to use it.")
                self._bump("sel")
                if not self._do_lips():
                    self.notes.append("Lip reading is off for this assessment. Press Read lips to read the picked face.")
                elif self._lips_allowed():
                    try:
                        self._read_lips()
                    except ValueError as e:
                        self.notes.append(str(e))
                    if self.language_found == "zh":
                        self.notes.append("Chinese lip words are in the Lips row. The transcript keeps the words from the sound.")
                else:
                    self.notes.append("Lip reading is English and Chinese only, so this mouth was not read.")
        elif self.has_video:
            self._skip_faces()

    def _analyze_chunks(self, audio, media_path: Path, spec_thread, spec_error: list):
        """Assess one stretch at a time: sound, then English, then faces, then lips.

        The face tracker stays open across stretches, so a person keeps one
        identity. Frames decoded for a stretch stay available for lip reading.
        """
        length = self._section_length()
        duration = len(audio) / SR if audio is not None else self.duration
        spans = section_spans(duration, length)
        words: list[dict] = []
        regions: list[dict] = []
        language = self.language
        info = None
        scan = None
        lips_through = 0
        lip_key = None
        finished = False
        try:
            if self.has_video and self._do_faces():
                scan = self._open_face_scan()
            for index, (start, end) in enumerate(spans):
                self._check_stop()
                last = index == len(spans) - 1
                if audio is not None and self._do_sound():
                    info, language = self._transcribe_span(
                        audio, media_path, start, end, last, index, len(spans),
                        words, regions, language)
                    self._translate_sound()
                if scan is not None:
                    self._advance_faces(scan, end, last, start)
                    self._store_faces(scan.tracks, scan.thumbs, scan.frame_count, done=False)
                    with self.lock:
                        self._join_broken_tracks()
                        self._sel_cache = None
                    if audio is not None and self.audio_words:
                        self._pin_speakers(audio)
                    elif not self.user_picked:
                        with self.lock:
                            listed = self._listed()
                            self.selected = self._default_selection() if listed else []
                        self._bump("sel")
                    if self._do_lips() and self.selected and self._lip_model_ready() and self._lips_allowed():
                        key = self._key()
                        reuse = lips_through if key == lip_key else 0
                        try:
                            self._read_lips(until_frame=scan.frame_count, reuse_before=reuse, required=False)
                        except ValueError as e:
                            if last:
                                self.notes.append(str(e))
                        lip_key = self._key()
                        lips_through = scan.frame_count
                    elif self._do_lips() and self.language_found not in (None, "en", "zh") and last:
                        self.notes.append("Lip reading is English and Chinese only, so this mouth was not read.")
            if audio is None or not self._do_sound():
                self._skip_sound(audio)
            elif info is None:
                raise ValueError("no sound to transcribe")
            else:
                if language is not None:
                    info.language = language
                    self.language_found = language
                if info.language != "en":
                    self.notes.append("Confidence is the recognizer's own word probability. The fitted English scores are not used.")
                elif self.models.whisper_size != "small":
                    self.notes.append("Confidence for this Whisper size is the model's own word probability.")
                extra = getattr(info, "note", "")
                if extra:
                    self.notes.append(extra)
            finished = True
        finally:
            if scan is not None:
                self._close_face_scan(scan, finished=finished and scan.frame_count > 0)
            if spec_thread is not None:
                spec_thread.join()
        if spec_error:
            raise spec_error[0]
        if self.has_video and scan is None:
            self._skip_faces()
        if self.has_video and scan is not None:
            self._store_faces(scan.tracks, scan.thumbs, scan.frame_count, done=True)
            listed = self._listed()
            if not listed:
                self.notes.append("No face was found in the picture. If you can see one, use Focus on an area "
                                  "and drag a box around the head and shoulders.")
            elif not self._lip_model_ready():
                self.notes.append("Lip-reading model not installed (run tools/setup_models.py); showing sound only.")
            else:
                if not self.user_picked:
                    self.selected = self._default_selection()
                if len(listed) > len(self.selected):
                    self.notes.append(f"{len(listed)} faces found. The lips shown are from the highlighted one; "
                                      "click another face and press Read lips to change.")
                if self._voices_match_faces() and len(listed) > len(self.face_speakers):
                    self.notes.append("A face that was not talking stays in the list. Click it and press Read lips to use it.")
                self._bump("sel")
                # The last stretch was read before tracks were joined for the finished list.
                # Read again only when that join changed the picked face.
                if self._do_lips() and self.selected and self._lips_allowed() and self._key() != lip_key:
                    try:
                        self._read_lips()
                    except ValueError as e:
                        self.notes.append(str(e))
                if not self._do_lips():
                    self.notes.append("Lip reading is off for this assessment. Press Read lips to read the picked face.")
                elif self.language_found == "zh" and self._lips_allowed():
                    self.notes.append("Chinese lip words are in the Lips row. The transcript keeps the words from the sound.")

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
        self.audio_words, self.english, self.regions = [], [], []
        self._bump("words")
        self.sound_audio = audio
        self._transcribe_sound(audio, self.path)
        if self.has_video and self.faces_done and self.audio_words:
            self._pin_speakers(audio)
            if not self.user_picked:
                self.selected = self._default_selection()
                self._bump("sel")
        self.notes = [n for n in self.notes if not n.startswith((
            "Cancelled the ", "The reference ", "Cancelling the ", "Using the original sound."))]
        self.notes.append(note)
        self._bump("words")

    def _transcribe_sound(self, audio: np.ndarray, path: Path):
        """Transcribe the sound. A section length publishes each finished stretch.

        Neighbouring sections overlap by SOUND_OVERLAP seconds so a word on the cut
        is heard in full. A word is kept in the section that contains the middle of
        the word. The first detected language is reused for the later sections.
        """
        duration = len(audio) / SR
        spans = section_spans(duration, self._section_length())
        words: list[dict] = []
        regions: list[dict] = []
        info = None
        language = self.language
        section_count = len(spans)
        for section_index, (start, end) in enumerate(spans):
            last = section_index == section_count - 1
            info, language = self._transcribe_span(
                audio, path, start, end, last, section_index, section_count,
                words, regions, language, together=True)
        self._report_part("sound", None)
        if info is None:
            raise ValueError("no sound to transcribe")
        if language is not None:
            info.language = language
            self.language_found = language
        # English is written from the finished sound words, before faces and lips use them.
        self._translate_sound(together=True)
        return info

    def _transcribe_span(self, audio, path, start, end, last, section_index, section_count,
                         words, regions, language, together: bool = False):
        """Transcribe one sound stretch and publish the words kept so far."""
        duration = len(audio) / SR
        label = "Transcribing sound" if section_count == 1 else f"Transcribing sound {clock(start)}–{clock(end)}"
        if together:
            self._report_part("sound", label, section_index / section_count)
        else:
            self._set(label, section_index / max(section_count, 1))
        overlap = SOUND_OVERLAP if section_count > 1 else 0.0
        slice_start = max(0.0, start - overlap)
        slice_end = min(duration, end + (0.0 if last else overlap))
        audio_slice = audio[int(round(slice_start * SR)):int(round(slice_end * SR))]

        def progress(fraction, section_index=section_index, section_count=section_count, label=label):
            self._check_stop()
            reached = (section_index + max(0.0, min(1.0, float(fraction)))) / section_count
            if together:
                self._report_part("sound", label, reached)
            else:
                self._set(label, reached)

        part_words, part_regions, info, _ = audio_path(
            path, self.models, language, audio=audio_slice, progress=progress)
        if language is None and info is not None:
            language = info.language
        part_words = offset_times(part_words, slice_start)
        part_regions = offset_times(part_regions, slice_start)
        if section_count > 1:
            part_words = [word for word in part_words if word_in_span(word, start, end, last)]
            part_regions = clip_regions(part_regions, start, duration if last else end)
        words.extend(part_words)
        regions.extend(part_regions)
        self.audio_words = list(words)
        self.regions = merge_regions(regions)
        if info is not None:
            self.language_found = info.language if language is None else language
        self._bump("words")
        return info, language

    def _translate_sound(self, together: bool = False):
        """Translate the sound words kept so far. Native words stay unchanged.

        This runs after the sound transcript of the current stretch, and before
        face finding and lip reading use those words. A phrase already translated
        is kept when the next stretch is added.
        """
        if not self._do_translate():
            if self.english:
                self.english = []
                self._bump("words")
            return
        language = self.language_found or self.language
        from .translate import caveat, skip_note, translate_words

        why = skip_note(language)
        if language == "en" or not self.audio_words:
            self.english = []
            return
        if why:
            self.english = []
            if why not in self.notes:
                self.notes.append(why)
            self._bump("words")
            return
        label = "Translating into English"
        def note(fraction):
            reached = max(0.0, min(1.0, float(fraction)))
            if together:
                self._report_part("english", label, reached)
            else:
                self._set(label, reached)

        note(0.0)
        try:
            self.english = translate_words(
                self.audio_words, language, self.english, stopped=self._check_stop, progress=note)
        except Exception as e:  # noqa: BLE001
            self.english = []
            note = "The English translation could not be written. The transcript stays in the spoken language."
            if note not in self.notes:
                self.notes.append(note)
            # A missing model is the usual offline case. Other failures are printed for the log.
            if "offline" not in str(e).lower() and "local" not in str(e).lower():
                traceback.print_exc()
        else:
            extra = caveat(language)
            if extra and extra not in self.notes:
                self.notes.append(extra)
            if self.english and "English is translated from the sound transcript." not in self.notes:
                self.notes.append("English is translated from the sound transcript.")
        finally:
            if together:
                self._report_part("english", None)
        self._bump("words")

    def _iter_frames(self):
        """Yield the 25 fps frames. The first pass decodes the file and keeps a copy when it fits."""
        store = self.frame_store
        if store is not None and store.ready:
            yield from store
            return
        # A chunked assessment pauses the decoder between stretches. Readers
        # use the frames already stored, and do not start a second decode.
        if store is not None and self._frame_copy_open and store.count and not store.failed:
            yield from store
            return
        if store is None or store.failed:
            yield from read_frames(self.path)
            return
        store.begin()
        finished = False
        try:
            for time_s, rgb in read_frames(self.path):
                if not store.failed:
                    store.append(rgb)
                yield time_s, rgb
            finished = True
        finally:
            # A reader that stops early must not leave a partial copy marked ready.
            if finished and not store.failed:
                store.finish()
            elif not store.ready:
                store.abort()

    def _open_face_scan(self, box: tuple[int, int, int, int] | None = None, frames=None):
        """Start one face tracker. The same tracker can continue across stretches."""
        scan = _FaceScan(box)
        source = frames if frames is not None else self._scan_frames()
        scan.frames = prefetch_frames(self.path, frames=source)
        return scan

    def _scan_frames(self):
        """Frames for a chunked face pass. A finished copy is read again. Otherwise decode and store."""
        store = self.frame_store
        if store is not None and store.ready:
            yield from store
            return
        yield from self._decode_and_store()

    def _decode_and_store(self):
        """Decode the file once, keeping frames so a later stretch can read them."""
        store = self.frame_store
        writing = store is not None and not store.failed and not store.ready
        if writing:
            store.begin()
            self._frame_copy_open = True
        finished = False
        try:
            for time_s, rgb in read_frames(self.path):
                if writing and not store.failed:
                    store.append(rgb)
                yield time_s, rgb
            finished = True
        finally:
            if writing:
                if finished and not store.failed:
                    store.finish()
                elif not store.ready:
                    store.abort()
                self._frame_copy_open = False

    def _next_scan_frame(self, scan: "_FaceScan"):
        """Next decoded frame, including one held back at the previous stretch."""
        if scan.held is not None:
            item = scan.held
            scan.held = None
            return item
        return next(scan.frames)

    def _track_scan_frame(self, scan: "_FaceScan", time_s: float, rgb: np.ndarray):
        """Find faces on one frame and add them to the open tracker."""
        import cv2

        frame_index = scan.frame_count
        scan.frame_count = frame_index + 1
        if frame_index == 0 and not self.width:
            self.height, self.width = rgb.shape[:2]
        box = scan.box
        view = np.ascontiguousarray(rgb[box[1]:box[3], box[0]:box[2]]) if box else rgb
        detections = []
        found = detect_faces(scan.tracker, view, time_s, scan.crops) if box is None else scan.tracker.faces(view, time_s)
        for points4, mouth_gap, bounds, mesh in found:
            detections.append((
                points4 + scan.crop_offset,
                mouth_gap,
                (bounds[0] + scan.crop_offset[0], bounds[1] + scan.crop_offset[1],
                 bounds[2] + scan.crop_offset[0], bounds[3] + scan.crop_offset[1]),
                mesh + scan.crop_offset,
            ))
        for track in assign_detections(scan.tracks, detections, frame_index, FPS, keep_mesh=True):
            x0, y0, x1, y1 = track.boxes[-1]
            area = (x1 - x0) * (y1 - y0)
            # Refresh the thumbnail when this face is clearly larger than the last saved crop.
            if area > 1.3 * scan.best_area.get(track.id, 0.0):
                thumb_margin = 0.25 * max(x1 - x0, y1 - y0)
                top, left = max(0, int(y0 - thumb_margin)), max(0, int(x0 - thumb_margin))
                patch = rgb[top:int(y1 + thumb_margin), left:int(x1 + thumb_margin)]
                if patch.size:
                    scale = 96 / max(patch.shape[:2])
                    patch = cv2.resize(patch, (max(1, int(patch.shape[1] * scale)),
                                               max(1, int(patch.shape[0] * scale))))
                    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))
                    if ok:
                        scan.thumbs[track.id] = encoded.tobytes()
                        scan.best_area[track.id] = area

    def _advance_faces(self, scan: "_FaceScan", until_s: float, last: bool, start_s: float):
        """Track frames until this stretch ends. The next stretch keeps the same tracker."""
        label = f"Finding faces {clock(start_s)}–{clock(until_s)}"
        self._set(label, start_s / self.duration if self.duration else 0.0)
        while True:
            try:
                time_s, rgb = self._next_scan_frame(scan)
            except StopIteration:
                scan.exhausted = True
                return
            self._check_stop()
            # The frame that reaches the cut belongs to the next stretch.
            if not last and scan.frame_count and time_s + 1e-6 >= until_s:
                scan.held = (time_s, rgb)
                return
            self._track_scan_frame(scan, time_s, rgb)
            if scan.frame_count % 10 == 0:
                self._set(f"Finding faces {clock(time_s)}",
                          min(1.0, (time_s / self.duration) if self.duration else 0.0))

    def _close_face_scan(self, scan: "_FaceScan", finished: bool):
        """Close the tracker. An unfinished decode drops the partial frame copy."""
        if scan.closed:
            return
        scan.closed = True
        scan.tracker.close()
        if scan.crops is not None:
            scan.crops.close()
        if not finished and self.frame_store is not None and not self.frame_store.ready:
            self.frame_store.abort()
            self._frame_copy_open = False
        elif finished and scan.frames is not None and not scan.exhausted:
            # Finish the decode so the stored frames are marked ready.
            for _ in scan.frames:
                pass
        scan.exhausted = True

    def _track_pass(self, stage: str, box: tuple[int, int, int, int] | None = None, report=None,
                    section_s: float = 0, on_prefix=None):
        """Run the face tracker over the file, on the whole picture or on one area of
        it (x0, y0, x1, y1). Returns (tracks with ids 0.., thumbnails by id, frame count).
        Track coordinates are always in whole-picture pixels.
        on_prefix, if given, is called after each section_s seconds of footage."""
        report = report or self._set
        report(stage, 0.0)
        scan = self._open_face_scan(box, frames=self._iter_frames())
        next_section_at = float(section_s) if section_s else 0.0
        try:
            while True:
                try:
                    time_s, rgb = self._next_scan_frame(scan)
                except StopIteration:
                    scan.exhausted = True
                    break
                self._check_stop()
                self._track_scan_frame(scan, time_s, rgb)
                if scan.frame_count % 10 == 1:
                    shown = stage if not section_s else f"{stage} {clock(time_s)}"
                    report(shown, min(1.0, (time_s / self.duration) if self.duration else 0.0))
                if on_prefix and section_s and time_s + 1e-6 >= next_section_at:
                    on_prefix(scan.tracks, scan.thumbs, scan.frame_count)
                    next_section_at += float(section_s)
        finally:
            self._close_face_scan(scan, finished=scan.exhausted)
        return scan.tracks, scan.thumbs, scan.frame_count

    def _copy_tracks(self, tracks: list[Track]) -> list[Track]:
        """Copy tracks so a later frame cannot change a face list already shown."""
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
        """Publish the faces found so far. `done` is false while later sections are still running."""
        with self.lock:
            self.tracks = self._copy_tracks(tracks)
            self.thumbs = dict(thumbs)
            self.n_frames = max(n, self.n_frames if not done else n)
            if done:
                self.n_frames = n
            self.faces_ready = True
            self.faces_done = done
            if done:
                self._join_broken_tracks()
            self._sel_cache = None
            if not self.user_picked:
                listed = self._listed()
                self.selected = self._default_selection() if listed else []
        self._bump("faces")
        self._bump("sel")

    def _track(self, alongside_sound: bool = False):
        """Find faces for the open file. A face section length publishes the faces found so far."""
        report = (lambda stage, progress=None: self._report_part("faces", stage, progress)) if alongside_sound else None
        # Whole-file assessment publishes faces once, at the end. A shared length
        # uses the chunked path instead of this pass.
        section = 0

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
        if not self._do_faces():
            raise ValueError("face finding is off for this assessment")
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
        """Search one area again, then join the pieces of each re-found face into one track."""
        tracks, thumbs, _ = self._track_pass("Finding faces in the chosen area", box)
        with self.lock:
            next_id = max([track.id for track in self.tracks], default=-1) + 1
            new = []
            found = [track for track in tracks if len(track.frames) >= MIN_TRACK]
            # A small face is lost and re-found many times; list the pieces of one face as one face.
            while found:
                ids = set(self._default_selection(found))
                parts = sorted((track for track in found if track.id in ids), key=lambda track: track.frames[0])
                found = [track for track in found if track.id not in ids]
                # (frame, piece index, index inside that piece), in time order.
                order = sorted((frame, piece_index, point_index)
                               for piece_index, track in enumerate(parts)
                               for point_index, frame in enumerate(track.frames))
                one = Track(id=next_id + len(new))
                for frame, piece_index, point_index in order:
                    one.frames.append(frame)
                    one.points4.append(parts[piece_index].points4[point_index])
                    one.mouth_open.append(parts[piece_index].mouth_open[point_index])
                    one.boxes.append(parts[piece_index].boxes[point_index])
                    one.mesh.append(parts[piece_index].mesh[point_index])
                thumb = next((thumbs[track.id] for track in sorted(parts, key=lambda track: -len(track.frames))
                              if track.id in thumbs), None)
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
        if self.sound_audio is not None and self.audio_words:
            self._pin_speakers(self.sound_audio, choose=False)
        if new and self._lip_model_ready() and self._lips_allowed() and self._selection()["lip_segments"]:
            try:
                self._read_lips()
            except ValueError as e:
                self.notes.append(str(e))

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
        if not self._do_faces():
            raise ValueError("face finding is off for this assessment")
        if not self.faces_done:
            raise ValueError("faces haven't been found yet")
        if not self._lip_model_ready():
            raise ValueError("lip-reading model not installed (run tools/setup_models.py)")
        if not self.selected:
            raise ValueError("pick a face first")
        if not self._lips_allowed():
            raise ValueError("lip reading is English and Chinese only")
        self._start(self._read_lips)

    def _read_lips(self, until_frame: int | None = None, reuse_before: int = 0, required: bool = True):
        """Crop the picked mouth, then read each on-screen stretch.

        Cropping uses up to 4 threads. Lip reading itself stays on one model, one
        window at a time. until_frame stops at the footage assessed so far.
        reuse_before keeps lip words from stretches that already ended, and
        reads again any stretch that continues into the new footage.
        """
        from .vsr import split_windows, vsr_word_features

        with self.lock:
            selection = self._selection()
            cache_key = selection["key"]
        lip_stretches = []
        for start, end in selection["lip_segments"]:
            if until_frame is not None:
                end = min(end, until_frame)
            if end - start >= MIN_STRETCH:
                lip_stretches.append((start, end))
        kept_words = []
        if reuse_before and cache_key in self.lip_cache:
            kept_words = [word for word in self.lip_cache[cache_key]
                          if float(word["end"]) <= reuse_before / FPS + 1e-3]
            lip_stretches = [(start, end) for start, end in lip_stretches if end > reuse_before]
            # A stretch that continues is read again from its start, so drop the
            # earlier words that fall inside that stretch.
            if lip_stretches:
                cut = lip_stretches[0][0] / FPS
                kept_words = [word for word in kept_words if float(word["start"]) < cut - 1e-3]
        if not lip_stretches:
            if kept_words:
                with self.lock:
                    self.lip_cache[cache_key] = kept_words
                    self.notes = [note for note in self.notes if not note.startswith("Lip reading is off")]
                self._bump("words")
                self._bump("sel")
                return
            if not required:
                return
            widths = [face_width(track) for track in (self._track_by_id(i) for i in self.selected) if track]
            if widths and max(widths) < READ_FACE_PX:
                raise ValueError("the picked face is too small to lip-read")
            raise ValueError("the picked face is on screen too briefly to lip-read")
        alignment_points = selection["pts"]
        face_seen = selection["seen"]
        face_owner = selection["owner"]
        mouth_opening = selection["mouth_open"]
        average_face = stable_reference()
        crops = [np.zeros((end - start, 96, 96), dtype=np.uint8) for start, end in lip_stretches]
        last_frame, stretch_index = lip_stretches[-1][1], 0
        self._set("Cropping the mouth", 0.0)
        workers = max(1, min(4, os.cpu_count() or 1))

        def crop_one(stretch_i, frame_i, rgb):
            start, end = lip_stretches[stretch_i]
            affine_warp, smoothed_points = crop_transform(
                alignment_points[start:end], frame_i - start, average_face)
            if affine_warp is not None:
                crops[stretch_i][frame_i - start] = crop_frame(rgb, affine_warp, smoothed_points)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = []
            for frame_index, (_, rgb) in enumerate(prefetch_frames(self.path, frames=self._iter_frames())):
                self._check_stop()
                if frame_index >= last_frame:
                    break
                while stretch_index < len(lip_stretches) and frame_index >= lip_stretches[stretch_index][1]:
                    stretch_index += 1
                if stretch_index < len(lip_stretches) and lip_stretches[stretch_index][0] <= frame_index:
                    pending.append(pool.submit(crop_one, stretch_index, frame_index, rgb))
                # Keep a few crops in flight, and wait for the oldest before decoding further.
                if len(pending) >= workers * 3:
                    pending.pop(0).result()
                if frame_index % 10 == 0:
                    self._set("Cropping the mouth", frame_index / last_frame)
            for future in pending:
                future.result()

        self._set("Reading lips", 0.0)
        chinese = self.language_found == "zh"
        fitted = True
        if chinese:
            reader = self.models.zh_lip_reader()
        else:
            reader, fitted, note = self.models.english_reader(self.sound_audio)
            if note and note not in self.notes:
                self.notes.append(note)
        lip_confidence = None if chinese or not fitted else self.models.lip_conf()
        use_av = (not chinese) and bool(getattr(reader, "needs_audio", False))
        if not chinese and not fitted:
            score_note = "These lip words use the decoder probability. The fitted lip scores stay with the default visual reader."
            if score_note not in self.notes:
                self.notes.append(score_note)
        total_frames = sum(end - start for start, end in lip_stretches)
        frames_done, lip_words = 0, list(kept_words)
        # A shared length already stops at the stretch. Whole file reads every stretch.
        lip_section = 0
        next_lip_at = 0.0
        for (start, end), mouth_crops in zip(lip_stretches, crops):
            stretch_frames = end - start
            seen_frames = np.flatnonzero(~np.isnan(mouth_opening[start:end]))
            if len(seen_frames):
                motion = speaking_score(
                    Track(id=-1, frames=seen_frames.tolist(),
                          mouth_open=mouth_opening[start:end][seen_frames].tolist()),
                    stretch_frames)
            else:
                motion = np.full(stretch_frames, np.nan)
            words = []
            for window_index, (window_start, window_end) in enumerate(split_windows(stretch_frames, motion)):
                self._check_stop()
                crops_here = mouth_crops[window_start:window_end]
                if use_av:
                    from .asr import SR
                    a = int(round((start + window_start) / FPS * SR))
                    b = int(round((start + window_end) / FPS * SR))
                    heard = reader.recognise(crops_here, self.sound_audio[a:b], t0=window_start / FPS)
                else:
                    heard = reader.recognise(crops_here, t0=window_start / FPS)
                for word in heard:
                    word["window"] = window_index
                    words.append(word)
                frames_done += window_end - window_start
                reached = (start + window_end) / FPS
                label = "Reading lips" if not lip_section else f"Reading lips {clock(reached)}"
                self._set(label, frames_done / total_frames)
            if words:
                features = vsr_word_features(words, face_seen[start:end], motion)
                probabilities = (lip_confidence.predict(features) if lip_confidence
                                 else [word["p_dec_mean"] for word in words])
                for word, probability in zip(words, probabilities):
                    word_start = float(word["start"]) + start / FPS
                    word_end = float(word["end"]) + start / FPS
                    mid_frame = min(self.n_frames - 1, int(round((word_start + word_end) / 2 * FPS)))
                    record = {"word": word["word"], "start": word_start, "end": word_end,
                              "confidence": float(probability),
                              "confidence_raw": float(word["p_dec_mean"]), "source": "lips"}
                    if face_owner[mid_frame] >= 0:
                        record["face_track"] = int(face_owner[mid_frame])
                    lip_words.append(record)
            if lip_section and end / FPS + 1e-6 >= next_lip_at:
                with self.lock:
                    self.lip_cache[cache_key] = list(lip_words)
                self._bump("words")
                self._bump("sel")
                while next_lip_at <= end / FPS + 1e-6:
                    next_lip_at += float(lip_section)
        with self.lock:
            self.lip_cache[cache_key] = lip_words
            self.notes = [note for note in self.notes if not note.startswith("Lip reading is off")]
        self._bump("words")
        self._bump("sel")

    # ---------------------------------------------------------------- faces and selection

    def _listed(self) -> list[Track]:
        return [t for t in self.tracks if len(t.frames) >= MIN_TRACK]

    def _track_place(self, track: Track):
        """Average centre and width of one track, used to decide whether two pieces are the same person."""
        boxes = np.array(track.boxes)
        center_x = (boxes[:, 0] + boxes[:, 2]).mean() / 2
        center_y = (boxes[:, 1] + boxes[:, 3]).mean() / 2
        width = (boxes[:, 2] - boxes[:, 0]).mean()
        return center_x, center_y, width

    def _join_broken_tracks(self):
        """Join pieces of one person into one listed face.

        The tracker starts a new track when a face is lost for more than a second
        or jumps. Pieces that never share a frame, and sit in about the same place
        at about the same size, are treated as that same person.
        """
        listed = sorted(self._listed(), key=lambda track: -len(track.frames))
        short = [track for track in self.tracks if len(track.frames) < MIN_TRACK]
        groups: list[list[Track]] = []
        claimed: set[int] = set()
        for seed in listed:
            if seed.id in claimed:
                continue
            group = [seed]
            claimed.add(seed.id)
            used_frames = set(seed.frames)
            seed_x, seed_y, seed_width = self._track_place(seed)
            for track in listed:
                if track.id in claimed:
                    continue
                center_x, center_y, width = self._track_place(track)
                same_place = np.hypot(center_x - seed_x, center_y - seed_y) < 1.5 * max(seed_width, width)
                similar_size = 0.5 < width / max(seed_width, 1e-6) < 2.0
                if used_frames.isdisjoint(track.frames) and same_place and similar_size:
                    group.append(track)
                    claimed.add(track.id)
                    used_frames.update(track.frames)
            groups.append(group)

        joined = []
        id_map = {}
        for group in groups:
            keeper = max(group, key=lambda track: len(track.frames))
            for track in group:
                id_map[track.id] = keeper.id
            if len(group) == 1:
                joined.append(keeper)
                continue
            one = Track(id=keeper.id)
            seen = set()
            order = sorted(
                (frame, piece_index, point_index)
                for piece_index, track in enumerate(group)
                for point_index, frame in enumerate(track.frames)
            )
            for frame, piece_index, point_index in order:
                if frame in seen:
                    continue
                seen.add(frame)
                piece = group[piece_index]
                one.frames.append(frame)
                one.points4.append(piece.points4[point_index])
                one.mouth_open.append(piece.mouth_open[point_index])
                one.boxes.append(piece.boxes[point_index])
                if point_index < len(piece.mesh):
                    one.mesh.append(piece.mesh[point_index])
            if keeper.id not in self.thumbs:
                thumb = next((self.thumbs[track.id] for track in group if track.id in self.thumbs), None)
                if thumb:
                    self.thumbs[keeper.id] = thumb
            for track in group:
                if track.id != keeper.id:
                    self.thumbs.pop(track.id, None)
                    if track.id in self.areas and keeper.id not in self.areas:
                        self.areas[keeper.id] = self.areas.pop(track.id)
                    else:
                        self.areas.pop(track.id, None)
            joined.append(one)
        self.tracks = joined + short
        self.selected = list(dict.fromkeys(id_map.get(track_id, track_id) for track_id in self.selected))
        self.face_speakers = {id_map.get(track_id, track_id): speaker
                              for track_id, speaker in self.face_speakers.items()}

    def _all_frames(self) -> list[np.ndarray]:
        """Every 25 fps frame, for matching a voice to the face that is talking."""
        frames = []
        for _, rgb in self._iter_frames():
            frames.append(rgb)
        return frames

    def _pin_speakers(self, audio: np.ndarray, choose: bool = True):
        """Group the words by voice, then link each voice to the face talking at that time.

        A face that is not linked stays in the list. The user can still pick it.
        """
        words = [word for word in self.audio_words if word.get("source", "audio") == "audio"]
        listed = self._listed()
        if audio is None or not words or not listed:
            return
        self._set("Matching voices to faces")
        self.notes = [note for note in self.notes if not note.startswith("Voices could not be matched")]
        try:
            from .speakers import label_words, link_faces

            labels = label_words(audio, words)
            frames = self._all_frames()
            links = link_faces(words, labels, listed, max(self.n_frames, len(frames)),
                               audio=audio, frames=frames)
        except Exception as e:  # noqa: BLE001
            # A missing speaker model leaves the face list as the tracker found it.
            self.notes.append("Voices could not be matched to faces: " + str(e))
            return
        with self.lock:
            self.face_speakers = {track_id: speaker for speaker, track_id in links.items()}
            self.speaker_words = {}
            for label in labels:
                if label:
                    self.speaker_words[label] = self.speaker_words.get(label, 0) + 1
            self.speakers_pinned = True
            for word, label in zip(words, labels):
                word["speaker"] = label
                if label in links:
                    word["face_track"] = links[label]
            chosen = self._linked_face()
            if choose and not self.user_picked and chosen is not None:
                self.selected = [chosen]
        self._bump("faces")
        self._bump("sel")

    def _linked_face(self) -> int | None:
        """The linked face whose speaker said the most words. None when no face was linked."""
        if not self.speakers_pinned or not self.face_speakers:
            return None
        return max(self.face_speakers, key=lambda track_id: self.speaker_words.get(self.face_speakers[track_id], 0))

    def _default_selection(self, among: list[Track] | None = None) -> list[int]:
        """The face on screen longest, plus tracks that never overlap it in time and sit
        in about the same place at about the same size (the tracker lost and re-found it)."""
        listed = self._listed() if among is None else among
        if not listed:
            return []

        def where(track: Track):
            boxes = np.array(track.boxes)
            center_x = (boxes[:, 0] + boxes[:, 2]).mean() / 2
            center_y = (boxes[:, 1] + boxes[:, 3]).mean() / 2
            width = (boxes[:, 2] - boxes[:, 0]).mean()
            return center_x, center_y, width

        if among is None:
            pinned = self._linked_face()
            if pinned is not None and any(track.id == pinned for track in listed):
                return [pinned]
        main = max(listed, key=lambda track: len(track.frames))
        main_x, main_y, main_width = where(main)
        chosen, used_frames = [main], set(main.frames)
        for track in sorted((track for track in listed if track is not main),
                            key=lambda track: -len(track.frames)):
            center_x, center_y, width = where(track)
            same_place = np.hypot(center_x - main_x, center_y - main_y) < 1.5 * max(main_width, width)
            similar_size = 0.5 < width / main_width < 2.0
            if used_frames.isdisjoint(track.frames) and same_place and similar_size:
                chosen.append(track)
                used_frames.update(track.frames)
        return [track.id for track in sorted(chosen, key=lambda track: track.frames[0])]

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
        """Cache key for the current selection and any hand corrections."""
        selected_ids = [track_id for track_id in self.selected]
        corrections = {}
        for track_id in selected_ids:
            keyframes = self.manual.get(track_id) or self.keyframes.get(track_id) or {}
            corrections[str(track_id)] = {
                str(frame): np.round(points, 1).tolist() for frame, points in sorted(keyframes.items())
            }
        # The audio-visual reader writes different words, so its cache is separate.
        heard = bool(getattr(self.models, "use_av", False)) and self.language_found != "zh"
        lips = getattr(self.models, "lip_model", "auto_avsr")
        av_model = getattr(self.models, "av_model", "off")
        return json.dumps([selected_ids, corrections, heard, lips, av_model], sort_keys=True)

    def _selection(self) -> dict:
        """Per-frame points, crop outline, and owner for the picked face or faces.

        Short gaps of at most GAP frames are bridged by interpolating the points
        for the overlay. Lip reading uses `lip_segments`: consecutive frames
        where the face was seen. A stretch shorter than MIN_STRETCH frames is
        dropped, because there is too little mouth movement to lip-read.
        """
        key = self._key()
        if self._sel_cache and self._sel_cache["key"] == key:
            return self._sel_cache
        frame_count = self.n_frames
        points = np.full((frame_count, 4, 2), np.nan)
        owner = np.full(frame_count, -1, dtype=np.int16)
        mouth_open = np.full(frame_count, np.nan)
        for track_id in self.selected:
            frames, track_points, track_mouth = self._track_points(track_id)
            if not len(frames):
                continue
            # The first selected face keeps a frame. A later face fills only the frames still empty.
            free = owner[frames] < 0
            free_frames = frames[free]
            points[free_frames] = track_points[free]
            owner[free_frames] = track_id
            mouth_open[free_frames] = track_mouth[free]
        seen = owner >= 0
        seen_frames = np.flatnonzero(seen)
        stretches = []
        if len(seen_frames):
            cuts = np.flatnonzero(np.diff(seen_frames) > GAP)
            starts = np.concatenate([[0], cuts + 1])
            ends = np.concatenate([cuts, [len(seen_frames) - 1]])
            for start_i, end_i in zip(starts, ends):
                start, end = int(seen_frames[start_i]), int(seen_frames[end_i]) + 1
                if end_i - start_i + 1 >= MIN_STRETCH:
                    stretches.append((start, end))
                    present = seen_frames[start_i:end_i + 1]
                    if len(present) < end - start:  # bridge short gaps for the overlay only
                        for point in range(4):
                            for axis in range(2):
                                points[start:end, point, axis] = np.interp(
                                    np.arange(start, end), present, points[present, point, axis])
                else:
                    points[start:end] = np.nan
        # Lip reading uses only frames where the face was actually seen.
        lip_segments = []
        run_start = None
        previous = None
        for frame in seen_frames:
            frame = int(frame)
            if previous is None or frame != previous + 1:
                if run_start is not None and previous - run_start + 1 >= MIN_STRETCH:
                    lip_segments.append((run_start, previous + 1))
                run_start = frame
            previous = frame
        if run_start is not None and previous - run_start + 1 >= MIN_STRETCH:
            lip_segments.append((run_start, previous + 1))
        selected_tracks = [self._track_by_id(track_id) for track_id in self.selected]
        widths = [face_width(track) for track in selected_tracks if track is not None]
        if widths and max(widths) < READ_FACE_PX:
            lip_segments = []
        quads = np.full((frame_count, 4, 2), np.nan)
        average_face = stable_reference()
        for start, end in stretches:
            stretch_points = points[start:end]
            for offset in range(end - start):
                affine_warp, smoothed_points = crop_transform(stretch_points, offset, average_face)
                if affine_warp is not None:
                    quads[start + offset] = crop_quad(affine_warp, smoothed_points)
        inside = np.zeros(frame_count, dtype=bool)
        for start, end in stretches:
            inside[start:end] = True
        points[~inside] = np.nan
        self._sel_cache = {"key": key, "pts": points, "quads": quads, "owner": owner, "seen": seen,
                           "mouth_open": mouth_open, "segments": stretches, "lip_segments": lip_segments}
        return self._sel_cache

    def select(self, ids: list[int]):
        """Choose which listed faces to lip-read. Several ids can be pieces of one person."""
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
        """Small status object the review page polls while a file is opening or playing."""
        with self.lock:
            return {"file": str(self.path), "name": self.path.name, "busy": self.busy, "stage": self.stage,
                    "progress": self.progress, "error": self.error, "notes": list(self.notes),
                    "rev": dict(self.rev), "duration": self.duration, "has_audio": self.has_audio,
                    "has_video": self.has_video, "faces_done": self.faces_done,
                    "faces_ready": self.faces_ready,
                    "lips_available": self._lip_model_ready(), "language": self.language_found,
                    "saved": list(self.saved), "reference": dict(self.reference) if self.reference else None,
                    "sections": dict(self.sections),
                    "weights": {
                        "whisper": self.models.whisper_size,
                        "lips": getattr(self.models, "lip_model", "auto_avsr"),
                        "av": bool(self.models.use_av),
                        "av_model": getattr(self.models, "av_model", "off"),
                    }}

    def _voices_match_faces(self) -> bool:
        """True when each found voice was linked to its own face."""
        if not self.speakers_pinned or not self.face_speakers or not self.speaker_words:
            return False
        return len(self.speaker_words) == len(self.face_speakers) == len(set(self.face_speakers.values()))

    def _face_speaker_label(self, track_id: int) -> str | None:
        """Speaker id for a face. Hidden when the voices and the faces do not line up."""
        if not self._voices_match_faces():
            return None
        return self.face_speakers.get(track_id)

    def _face_speaking(self, track_id: int) -> bool | None:
        """True when this face was linked to a voice. False only when the voice match is clean."""
        if not self._voices_match_faces():
            return None
        return track_id in self.face_speakers

    def faces_payload(self) -> dict:
        """Listed faces, picture size, and the mesh edges used to draw them."""
        with self.lock:
            faces = []
            for t in self._listed():
                width = float(np.median([b[2] - b[0] for b in t.boxes]))
                faces.append({"id": t.id, "kind": "tracked", "first": t.frames[0], "last": t.frames[-1],
                              "count": len(t.frames), "thumb": t.id in self.thumbs, "width": round(width),
                              "small": width < SMALL_FACE_PX,
                              "area": list(self.areas[t.id]) if t.id in self.areas else None,
                              "speaker": self._face_speaker_label(t.id),
                              "speaking": self._face_speaking(t.id)})
            for tid, kf in sorted(self.manual.items()):
                fs = sorted(kf)
                first, last = (0, self.n_frames - 1) if len(fs) == 1 else (fs[0], fs[-1])
                faces.append({"id": tid, "kind": "manual", "first": first, "last": last,
                              "count": last - first + 1, "thumb": False})
            return {"faces": faces, "n_frames": self.n_frames, "fps": FPS, "width": self.width,
                    "height": self.height, "mesh_scale": MESH_SCALE, **_mesh_edges()}

    def mesh_bytes(self, tid: int) -> bytes:
        """Binary mesh for one tracked face.

        Layout: int32 frame count, then that many int32 frame numbers, then
        frame-count * 478 * 2 int16 coordinates. Coordinates are pixels * MESH_SCALE.
        """
        track = self._track_by_id(tid)
        if track is None or not track.mesh:
            return np.zeros(1, dtype=np.int32).tobytes()
        frame_count = len(track.mesh)
        return (np.array([frame_count], dtype=np.int32).tobytes()
                + np.array(track.frames, dtype=np.int32).tobytes()
                + np.stack(track.mesh).astype(np.int16).tobytes())

    def selection_payload(self) -> dict:
        """Picked faces, per-frame mouth points, and the mouth-patch outline."""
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
        """Words for the review page. Short keys keep the poll small:
        w word, s start seconds, e end seconds, c confidence percent,
        src audio/lips/both, ca sound confidence, cl lip confidence, face track id.
        """
        def view(words):
            return [{"w": word["word"], "s": round(word["start"], 3), "e": round(word["end"], 3),
                     "c": _pct(word["confidence"]), "src": word["source"],
                     "ca": _pct(word.get("confidence_audio")),
                     "cl": _pct(word.get("confidence_lips")), "face": word.get("face_track")}
                    for word in words]

        with self.lock:
            lips = self._lip_words()
            words, mism = self.combined()
            return {"audio": view(self.audio_words), "lips": view(lips or []), "lips_read": lips is not None,
                    "combined": view(words), "regions": self.regions,
                    "english": [{"text": line["text"], "s": round(line["start"], 3), "e": round(line["end"], 3)}
                                for line in self.english],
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
        rgb = None
        if self.frame_store is not None and (self.frame_store.ready or self.frame_store.count):
            rgb = self.frame_store.frame(frame)
        if rgb is None:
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
            english_path = self.path.parent / f"{self.path.stem}.en.txt"
            if self.english:
                clash.append(str(english_path))
            clash = [c for c in clash if Path(c).exists() and c not in self.saved]
            if clash and not overwrite:
                raise FileExistsError(*clash)
            paths = write_all(self.path.parent, self.path.stem, ["txt", "jsonl", "quality"], words, self.regions, mism)
            if self.english:
                from .translate import write_english
                write_english(english_path, self.english)
                paths.append(english_path)
            self.saved = [str(p) for p in paths]
            return self.saved
