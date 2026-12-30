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
        """Decode frames into the queue, then mark the end."""
        try:
            source = frames if frames is not None else read_frames(path, fps)
            # Each decoded frame waits in the queue until the caller takes it.
            for frame_pair in source:
                pending.put(frame_pair)
        except BaseException as error:  # noqa: BLE001
            failure.append(error)
        finally:
            pending.put(None)

    threading.Thread(target=run, daemon=True).start()
    # Hand frames to the caller until the decoder marks the end.
    while True:
        frame_pair = pending.get()
        # None means the decoder finished. A stored failure is raised here.
        if frame_pair is None:
            if failure:
                raise failure[0]
            return
        yield frame_pair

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

    extension = path.suffix.lower()
    with av.open(str(path)) as container:
        picture_codecs = [stream.codec_context.name for stream in _picture_streams(container)]
        sound_codecs = [stream.codec_context.name for stream in container.streams if stream.type == "audio"]
    # A file with a picture is playable only when the browser can decode that picture and its sound.
    if picture_codecs:
        return (extension in PLAYABLE_VIDEO and picture_codecs[0] in ("h264", "vp8", "vp9", "av1")
                and (not sound_codecs or sound_codecs[0] in ("aac", "mp3", "opus", "vorbis")))
    return bool(sound_codecs) and sound_codecs[0] in PLAYABLE_AUDIO.get(extension, ())


def make_preview(source_path: Path, preview_path: Path, audio: np.ndarray | None, has_video: bool,
                 progress=None, frames=None):
    """A copy any browser can play: H.264 at 25 fps (the same frames the analysis sees)
    plus 16 kHz mono AAC. Pass `frames` to encode an already decoded sequence."""
    from fractions import Fraction

    import av

    with av.open(str(preview_path), "w") as output:
        sound_stream = None
        # Sound is written only when the file has samples.
        if audio is not None and len(audio):
            sound_stream = output.add_stream("aac", rate=SR)
            sound_stream.layout = "mono"
        sample_index = 0

        def push_audio(until_sample: int | None):
            """Encode sound up to one sample, in blocks of 1024."""
            nonlocal sample_index
            sample_end = len(audio) if until_sample is None else min(len(audio), until_sample)
            # Each block is one AAC frame. The last partial block waits until the end.
            while sample_index < sample_end and (until_sample is None or sample_end - sample_index >= 1024):
                sound_chunk = np.ascontiguousarray(audio[sample_index:sample_index + 1024], dtype=np.float32)
                audio_frame = av.AudioFrame.from_ndarray(sound_chunk[None, :], format="fltp", layout="mono")
                audio_frame.sample_rate = SR
                audio_frame.pts = sample_index
                audio_frame.time_base = Fraction(1, SR)
                sample_index += len(sound_chunk)
                # The encoder can emit more than one packet for a block.
                for packet in sound_stream.encode(audio_frame):
                    output.mux(packet)

        # A picture is encoded frame by frame, with the matching sound kept alongside.
        if has_video:
            video_stream = None
            source = frames if frames is not None else read_frames(source_path)
            # Each 25 fps frame is encoded, then the sound up to that frame's end is written.
            for frame_index, (time_s, rgb) in enumerate(source):
                # The first frame sets the even picture size the encoder needs.
                if video_stream is None:
                    height, width = rgb.shape[:2]
                    video_stream = output.add_stream("libx264", rate=int(FPS), options={"crf": "20", "preset": "veryfast"})
                    video_stream.width = width - width % 2
                    video_stream.height = height - height % 2
                    video_stream.pix_fmt = "yuv420p"
                video_frame = av.VideoFrame.from_ndarray(
                    np.ascontiguousarray(rgb[:video_stream.height, :video_stream.width]), format="rgb24")
                video_frame.pts = frame_index
                video_frame.time_base = Fraction(1, int(FPS))
                # The encoder can emit more than one packet for a frame.
                for packet in video_stream.encode(video_frame):
                    output.mux(packet)
                if sound_stream is not None:
                    push_audio(int((time_s + 1 / FPS) * SR))
                if progress and frame_index % 25 == 0:
                    progress(time_s)
            # Flush the frames the encoder still holds.
            if video_stream is not None:
                # Write the picture packets the encoder still holds.
                for packet in video_stream.encode():
                    output.mux(packet)
        # Any sound left after the last picture, or the whole sound of a sound-only file, is written last.
        if sound_stream is not None:
            push_audio(None)
            # Write the sound packets the encoder still holds.
            for packet in sound_stream.encode():
                output.mux(packet)


def spectrogram(audio: np.ndarray):
    """(uint8 array (SPEC_BINS, cols): 0 = 80 dB below the loudest, 255 = loudest;
    low frequencies first, seconds per column)."""
    from scipy.signal import stft

    hop_samples = 160
    # A long file uses a wider hop so the picture stays within the column limit.
    while len(audio) / hop_samples > SPEC_MAX_COLS:
        hop_samples *= 2
    window_samples = max(400, hop_samples * 2)
    fft_samples = 512 if window_samples <= 512 else window_samples
    _, _, spectrum = stft(audio.astype(np.float32), fs=SR, nperseg=window_samples,
                          noverlap=window_samples - hop_samples, nfft=fft_samples,
                          window="hann", boundary="zeros", padded=False)
    magnitude = np.abs(spectrum).astype(np.float32)
    # A taller spectrum is pooled down to the fixed number of frequency rows.
    if magnitude.shape[0] != SPEC_BINS:
        pool_width = (magnitude.shape[0] - 1) // (SPEC_BINS - 1)
        magnitude = np.vstack([
            magnitude[:1],
            magnitude[1:1 + (SPEC_BINS - 1) * pool_width].reshape(SPEC_BINS - 1, pool_width, -1).max(1),
        ])
    decibels = 20 * np.log10(magnitude + 1e-7)
    loud_decibels = float(np.percentile(decibels, 99.9)) if decibels.size else 0.0
    picture = np.clip((decibels - (loud_decibels - 80.0)) / 80.0, 0, 1)
    return (picture * 255).astype(np.uint8), hop_samples / SR


def grab_frame(path: Path, time_s: float) -> np.ndarray | None:
    """The decoded RGB frame nearest to time_s."""
    import av

    with av.open(str(path)) as container:
        video_stream = container.streams.video[0]
        try:
            container.seek(max(0, int((time_s - 1.0) * av.time_base)), backward=True)
        except Exception:  # noqa: BLE001  (some containers can't seek; decode from the start)
            pass
        previous_frame = None
        # Decode forward until a frame reaches the requested time.
        for frame in container.decode(video_stream):
            # A frame with no time cannot be compared with the requested time.
            if frame.time is None:
                continue
            frame_time = float(frame.time)
            # The first frame at or after the requested time is compared with the one before it.
            if frame_time >= time_s:
                if previous_frame is not None and abs(previous_frame[0] - time_s) < abs(frame_time - time_s):
                    return previous_frame[1].to_ndarray(format="rgb24")
                return frame.to_ndarray(format="rgb24")
            previous_frame = (frame_time, frame)
        # The file ended before the requested time. The last decoded frame is the nearest.
        return previous_frame[1].to_ndarray(format="rgb24") if previous_frame else None


def _base64_array(array: np.ndarray, dtype) -> str:
    """Pack a numeric array as base64 so the review page can rebuild it."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def _percent(value):
    """Turn a 0..1 confidence into a percentage, or leave a missing value as None."""
    return None if value is None else round(float(value) * 100, 1)


_EDGES: dict = {}


def _mesh_edges() -> dict:
    """Flat [a, b, a, b, ...] landmark index pairs for drawing: the full mesh and the lips."""
    if not _EDGES:
        from mediapipe.tasks.python import vision

        connections = vision.FaceLandmarksConnections
        # The full mesh and the lips are stored as the same flat list of index pairs.
        for name, edges in (("mesh_edges", connections.FACE_LANDMARKS_TESSELATION),
                            ("lip_edges", connections.FACE_LANDMARKS_LIPS)):
            pairs = sorted({(min(edge.start, edge.end), max(edge.start, edge.end)) for edge in edges})
            _EDGES[name] = [index for pair in pairs for index in pair]
    return _EDGES


class Busy(Exception):
    """Raised when a second job is asked for while one is running."""
    pass


class Stopped(BaseException):
    """Raised inside an assessment after the review window asks it to stop."""


class _FaceScan:
    """One face-tracking pass. Chunked assessment keeps this open between stretches."""

    def __init__(self, box: tuple[int, int, int, int] | None = None):
        """Start a face scan, limited to the focus area when one was chosen."""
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
        """Open the file and prepare the review state."""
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
        self._selection_cache = None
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
        self.find_queries: list[str] = []
        self.find_matches: list[dict] = []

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

    def _start(self, job, *args):
        """Run one long job on a worker thread. A second job is refused while busy."""
        with self.lock:
            # A second job would share the models and the open file with the one already running.
            if self.busy:
                raise Busy(self.stage or "busy")
            self.busy, self.error = True, None

        def run():
            """Run the job and record any failure for the review page."""
            try:
                job(*args)
            except Stopped:
                pass
            except Exception as error:  # noqa: BLE001
                traceback.print_exc()
                self.error = f"{type(error).__name__}: {error}"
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
            # Nothing is running, so the stage line is left as it is.
            if not parts:
                return
            # One stage is shown as itself.
            if len(parts) == 1:
                self.stage, self.progress = parts[0]
                return
            labels, fractions = [], []
            # Each running stage contributes its name, and its percent when it has one.
            for name, fraction in parts:
                if fraction is None:
                    labels.append(name)
                else:
                    labels.append(f"{name} {round(fraction * 100)}%")
                    fractions.append(fraction)
            self.stage = " · ".join(labels)
            self.progress = sum(fractions) / len(fractions) if fractions else None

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
        # A file with neither sound nor picture cannot be assessed.
        if not (self.has_audio or self.has_video):
            raise ValueError("no sound or picture found in this file")
        audio = None
        if self.has_audio:
            self._set("Loading sound")
            audio = load_audio(media_path)
            # An empty sound track is treated as no sound.
            if not len(audio):
                self.has_audio, audio = False, None
            else:
                self.raw_audio = audio
                self.sound_audio = audio
        self.duration = max(video_duration(media_path) if self.has_video else 0.0,
                            len(audio) / SR if audio is not None else 0.0)
        sound_on = self._do_sound() and audio is not None
        faces_on = self._do_faces() and self.has_video
        # The assessment needs at least one of sound or faces.
        if not sound_on and not faces_on:
            raise ValueError("turn on sound or faces for this file")
        if not self._do_sound():
            # Lip reading uses the language chosen for the file when sound is not transcribed.
            self.language_found = self.language
        # A picture gets a frame count and a place to keep the decoded frames.
        if self.has_video and self.duration > 0:
            self.n_frames = max(1, int(round(self.duration * FPS)))
            self.frame_store = FrameStore(self.workdir)

        spec_thread = None
        spec_error: list[BaseException] = []
        if audio is not None:
            def draw_spectrogram():
                """Draw the spectrogram while the rest of the opening continues."""
                try:
                    picture, seconds_per_column = spectrogram(audio)
                    with self.lock:
                        self.spec, self.spec_dt = picture, seconds_per_column
                    self._bump("spec")
                except BaseException as error:  # noqa: BLE001
                    spec_error.append(error)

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
                """Report how far the playable copy has been written."""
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
                """Find faces while the sound is transcribed."""
                try:
                    self._track(alongside_sound=sound_on)
                except BaseException as error:  # noqa: BLE001
                    face_error.append(error)

            face_thread = threading.Thread(target=find_faces, daemon=True)
            face_thread.start()

        try:
            if sound_on:
                info = self._transcribe_sound(audio, media_path)
                # A language other than English has no fitted confidence scores.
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
            # No listed face means the picture had nothing the tracker could keep.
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
                # More faces than the picked one means the user can switch.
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
                    except ValueError as error:
                        self.notes.append(str(error))
                    if self.language_found in ("zh", "es", "fr", "ar"):
                        self.notes.append("Lip words are in the Lips row. The transcript keeps the words from the sound.")
                else:
                    self.notes.append("Lip reading is not available for this language, so this mouth was not read.")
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
            # Each stretch is transcribed, then searched for faces, then lip-read.
            for stretch_index, (start, end) in enumerate(spans):
                self._check_stop()
                last = stretch_index == len(spans) - 1
                if audio is not None and self._do_sound():
                    info, language = self._transcribe_span(
                        audio, media_path, start, end, last, stretch_index, len(spans),
                        words, regions, language)
                    self._translate_sound()
                if scan is not None:
                    self._advance_faces(scan, end, last, start)
                    self._store_faces(scan.tracks, scan.thumbs, scan.frame_count, done=False)
                    with self.lock:
                        self._join_broken_tracks()
                        self._selection_cache = None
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
                        except ValueError as error:
                            # A stretch that cannot be lip-read is reported only after the last stretch.
                            if last:
                                self.notes.append(str(error))
                        lip_key = self._key()
                        lips_through = scan.frame_count
                    elif self._do_lips() and self.language_found not in (None, "en", "zh", "es", "fr", "ar") and last:
                        self.notes.append("Lip reading is not available for this language, so this mouth was not read.")
            if audio is None or not self._do_sound():
                self._skip_sound(audio)
            elif info is None:
                raise ValueError("no sound to transcribe")
            else:
                if language is not None:
                    info.language = language
                    self.language_found = language
                # A language other than English has no fitted confidence scores.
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
                    except ValueError as error:
                        self.notes.append(str(error))
                if not self._do_lips():
                    self.notes.append("Lip reading is off for this assessment. Press Read lips to read the picked face.")
                elif self.language_found in ("zh", "es", "fr", "ar") and self._lips_allowed():
                    self.notes.append("Lip words are in the Lips row. The transcript keeps the words from the sound.")

    def apply_reference(self, path: Path, kind: str):
        """Start cancelling the chosen reference from the open file."""
        self._start(self._apply_reference, Path(path).expanduser(), kind)

    def clear_reference(self):
        """Start putting the original sound back."""
        self._start(self._clear_reference)

    def _apply_reference(self, path: Path, kind: str):
        """Cancel the reference, then transcribe the sound again."""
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
        """Transcribe the original sound again."""
        if self.raw_audio is None:
            raise ValueError("this file has no sound")
        self.reference = None
        self._retranscribe(self.raw_audio, "Using the original sound.")

    def _retranscribe(self, audio: np.ndarray, note: str):
        """Redraw the spectrogram and transcribe the given sound."""
        self._set("Drawing spectrogram")
        picture, seconds_per_column = spectrogram(audio)
        self.spec, self.spec_dt = picture, seconds_per_column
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
        self.notes = [note for note in self.notes if not note.startswith((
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
        # Each sound stretch is transcribed and published before the next one starts.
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
            """Report how far this sound stretch has been transcribed."""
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
        # Translation turned off clears any English line already shown.
        if not self._do_translate():
            if self.english:
                self.english = []
                self._bump("words")
            return
        language = self.language_found or self.language
        from .translate import caveat, skip_note, translate_words

        skip_reason = skip_note(language)
        # English needs no translation, and an empty transcript has nothing to translate.
        if language == "en" or not self.audio_words:
            self.english = []
            return
        # A language the translator cannot read is left in the spoken words.
        if skip_reason:
            self.english = []
            if skip_reason not in self.notes:
                self.notes.append(skip_reason)
            self._bump("words")
            return
        label = "Translating into English"
        def note(fraction):
            """Report how far the English translation has gone."""
            reached = max(0.0, min(1.0, float(fraction)))
            if together:
                self._report_part("english", label, reached)
            else:
                self._set(label, reached)

        note(0.0)
        try:
            self.english = translate_words(
                self.audio_words, language, self.english, stopped=self._check_stop, progress=note)
        except Exception as error:  # noqa: BLE001
            self.english = []
            failure_note = "The English translation could not be written. The transcript stays in the spoken language."
            if failure_note not in self.notes:
                self.notes.append(failure_note)
            # A missing model is the usual offline case. Other failures are printed for the log.
            if "offline" not in str(error).lower() and "local" not in str(error).lower():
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
        # A finished copy is read again without decoding the file.
        if store is not None and store.ready:
            yield from store
            return
        # A chunked assessment pauses the decoder between stretches. Readers
        # use the frames already stored, and do not start a second decode.
        if store is not None and self._frame_copy_open and store.count and not store.failed:
            yield from store
            return
        # With no copy, or a copy that failed, the file is decoded for this reader.
        if store is None or store.failed:
            yield from read_frames(self.path)
            return
        store.begin()
        finished = False
        try:
            # Each decoded frame is written to the copy, then handed to the caller.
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
        # A finished copy is read again. Otherwise the file is decoded and stored.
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
            # Each decoded frame is stored when the copy is still being written.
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
        # A frame held back at the previous stretch is the next frame to track.
        if scan.held is not None:
            held_frame = scan.held
            scan.held = None
            return held_frame
        return next(scan.frames)

    def _track_scan_frame(self, scan: "_FaceScan", time_s: float, rgb: np.ndarray):
        """Find faces on one frame and add them to the open tracker."""
        import cv2

        frame_index = scan.frame_count
        scan.frame_count = frame_index + 1
        # The first frame sets the picture size used by the review window.
        if frame_index == 0 and not self.width:
            self.height, self.width = rgb.shape[:2]
        box = scan.box
        # A focus area is cut out of the frame. The whole picture is searched as it is.
        view = np.ascontiguousarray(rgb[box[1]:box[3], box[0]:box[2]]) if box else rgb
        detections = []
        # A focus area is already a crop, so the small-face search is not run again inside it.
        found = detect_faces(scan.tracker, view, time_s, scan.crops) if box is None else scan.tracker.faces(view, time_s)
        # Each detection is shifted from the crop back into whole-picture pixels.
        for points4, mouth_gap, bounds, mesh in found:
            detections.append((
                points4 + scan.crop_offset,
                mouth_gap,
                (bounds[0] + scan.crop_offset[0], bounds[1] + scan.crop_offset[1],
                 bounds[2] + scan.crop_offset[0], bounds[3] + scan.crop_offset[1]),
                mesh + scan.crop_offset,
            ))
        # Each updated face may refresh its thumbnail when this view is larger.
        for track in assign_detections(scan.tracks, detections, frame_index, FPS, keep_mesh=True):
            left, top, right, bottom = track.boxes[-1]
            area = (right - left) * (bottom - top)
            # Refresh the thumbnail when this face is clearly larger than the last saved crop.
            if area > 1.3 * scan.best_area.get(track.id, 0.0):
                thumb_margin = 0.25 * max(right - left, bottom - top)
                crop_top = max(0, int(top - thumb_margin))
                crop_left = max(0, int(left - thumb_margin))
                patch = rgb[crop_top:int(bottom + thumb_margin), crop_left:int(right + thumb_margin)]
                # An empty crop cannot become a thumbnail.
                if patch.size:
                    scale = 96 / max(patch.shape[:2])
                    patch = cv2.resize(patch, (max(1, int(patch.shape[1] * scale)),
                                               max(1, int(patch.shape[0] * scale))))
                    encoded_ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))
                    if encoded_ok:
                        scan.thumbs[track.id] = encoded.tobytes()
                        scan.best_area[track.id] = area

    def _advance_faces(self, scan: "_FaceScan", until_s: float, last: bool, start_s: float):
        """Track frames until this stretch ends. The next stretch keeps the same tracker."""
        label = f"Finding faces {clock(start_s)}–{clock(until_s)}"
        self._set(label, start_s / self.duration if self.duration else 0.0)
        # Frames are tracked until this stretch ends or the file runs out.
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
            # The progress line is updated every 10 frames.
            if scan.frame_count % 10 == 0:
                self._set(f"Finding faces {clock(time_s)}",
                          min(1.0, (time_s / self.duration) if self.duration else 0.0))

    def _close_face_scan(self, scan: "_FaceScan", finished: bool):
        """Close the tracker. An unfinished decode drops the partial frame copy."""
        # A scan that was already closed is left alone.
        if scan.closed:
            return
        scan.closed = True
        scan.tracker.close()
        if scan.crops is not None:
            scan.crops.close()
        # An unfinished pass drops a copy that was never marked ready.
        if not finished and self.frame_store is not None and not self.frame_store.ready:
            self.frame_store.abort()
            self._frame_copy_open = False
        elif finished and scan.frames is not None and not scan.exhausted:
            # Finish the decode so the stored frames are marked ready.
            for _unused_frame in scan.frames:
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
            # Every frame of the file, or of the chosen area, is tracked in order.
            while True:
                try:
                    time_s, rgb = self._next_scan_frame(scan)
                except StopIteration:
                    scan.exhausted = True
                    break
                self._check_stop()
                self._track_scan_frame(scan, time_s, rgb)
                # The progress line is updated every 10 frames.
                if scan.frame_count % 10 == 1:
                    shown = stage if not section_s else f"{stage} {clock(time_s)}"
                    report(shown, min(1.0, (time_s / self.duration) if self.duration else 0.0))
                # A section length publishes the faces found so far at each cut.
                if on_prefix and section_s and time_s + 1e-6 >= next_section_at:
                    on_prefix(scan.tracks, scan.thumbs, scan.frame_count)
                    next_section_at += float(section_s)
        finally:
            self._close_face_scan(scan, finished=scan.exhausted)
        return scan.tracks, scan.thumbs, scan.frame_count

    def _copy_tracks(self, tracks: list[Track]) -> list[Track]:
        """Copy tracks so a later frame cannot change a face list already shown."""
        copies = []
        # Each track is copied so a later frame cannot change a list already shown.
        for track in tracks:
            copies.append(Track(
                id=track.id, frames=list(track.frames),
                points4=[points.copy() for points in track.points4],
                mouth_open=list(track.mouth_open),
                boxes=list(track.boxes),
                mesh=[mesh.copy() for mesh in track.mesh]))
        return copies

    def _store_faces(self, tracks: list[Track], thumbs: dict[int, bytes], frame_count: int, done: bool):
        """Publish the faces found so far. `done` is false while later sections are still running."""
        with self.lock:
            self.tracks = self._copy_tracks(tracks)
            self.thumbs = dict(thumbs)
            self.n_frames = max(frame_count, self.n_frames if not done else frame_count)
            # The finished pass sets the frame count to the frames actually tracked.
            if done:
                self.n_frames = frame_count
            self.faces_ready = True
            self.faces_done = done
            if done:
                self._join_broken_tracks()
            self._selection_cache = None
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

        def publish(tracks, thumbs, frame_count):
            """Show the faces found so far, before the pass finishes."""
            self._store_faces(tracks, thumbs, frame_count, done=False)

        tracks, thumbs, frame_count = self._track_pass(
            "Finding faces", report=report, section_s=section, on_prefix=publish if section else None)
        if alongside_sound:
            self._report_part("faces", None)
        self._store_faces(tracks, thumbs, frame_count, done=True)

    def focus(self, left: float, top: float, right: float, bottom: float):
        """Look for faces again inside one area of the picture. The tracker shrinks
        whatever it is given to a small fixed size, so a face that is a small part of
        the whole picture is often missed; given just the area around it, it is found."""
        if not self._do_faces():
            raise ValueError("face finding is off for this assessment")
        if not self.faces_done:
            raise ValueError("still finding faces")
        left, right = sorted((float(left), float(right)))
        top, bottom = sorted((float(top), float(bottom)))
        margin_x = FOCUS_MARGIN * (right - left)   # the tracker needs some surroundings
        margin_y = FOCUS_MARGIN * (bottom - top)
        box = (max(0, int(left - margin_x)), max(0, int(top - margin_y)),
               min(self.width, int(np.ceil(right + margin_x))), min(self.height, int(np.ceil(bottom + margin_y))))
        # An area smaller than the minimum cannot hold a head and shoulders.
        if box[2] - box[0] < FOCUS_MIN or box[3] - box[1] < FOCUS_MIN:
            raise ValueError("that area is too small: drag a box around the head and shoulders")
        self._start(self._focus, box)

    def _focus(self, box):
        """Search one area again, then join the pieces of each re-found face into one track."""
        tracks, thumbs, _frame_count = self._track_pass("Finding faces in the chosen area", box)
        with self.lock:
            next_id = max([track.id for track in self.tracks], default=-1) + 1
            new_tracks = []
            found = [track for track in tracks if len(track.frames) >= MIN_TRACK]
            # A small face is lost and re-found many times; list the pieces of one face as one face.
            while found:
                piece_ids = set(self._default_selection(found))
                parts = sorted((track for track in found if track.id in piece_ids), key=lambda track: track.frames[0])
                found = [track for track in found if track.id not in piece_ids]
                # (frame, piece index, index inside that piece), in time order.
                order = sorted((frame, piece_index, point_index)
                               for piece_index, track in enumerate(parts)
                               for point_index, frame in enumerate(track.frames))
                merged = Track(id=next_id + len(new_tracks))
                # The pieces are copied into one track, in time order.
                for frame, piece_index, point_index in order:
                    merged.frames.append(frame)
                    merged.points4.append(parts[piece_index].points4[point_index])
                    merged.mouth_open.append(parts[piece_index].mouth_open[point_index])
                    merged.boxes.append(parts[piece_index].boxes[point_index])
                    merged.mesh.append(parts[piece_index].mesh[point_index])
                thumb = next((thumbs[track.id] for track in sorted(parts, key=lambda track: -len(track.frames))
                              if track.id in thumbs), None)
                if thumb:
                    self.thumbs[merged.id] = thumb
                self.areas[merged.id] = box
                new_tracks.append(merged)
            self.tracks.extend(new_tracks)
            self._selection_cache = None
            self.notes = [note for note in self.notes
                          if not note.startswith(("No face was found", "No face found in the chosen"))]
            # An empty search tells the user to try a larger box or to add the face by hand.
            if not new_tracks:
                self.notes.append("No face found in the chosen area. Try a box that takes in the head and "
                                  "shoulders, or add the face by hand.")
            else:
                self.selected = [max(new_tracks, key=lambda track: len(track.frames)).id]
            # The face list, the selection, and the words all change when a face is added.
            for part in ("faces", "sel", "words"):
                self.rev[part] += 1
        if self.sound_audio is not None and self.audio_words:
            self._pin_speakers(self.sound_audio, choose=False)
        if new_tracks and self._lip_model_ready() and self._lips_allowed() and self._selection()["lip_segments"]:
            try:
                self._read_lips()
            except ValueError as error:
                self.notes.append(str(error))

    def _lip_model_ready(self) -> bool:
        """Return whether the lip reader for the current language is installed."""
        from .vsr_multi import available as multi_available, reads as multi_reads
        # Spanish, French, Arabic, and Chinese use the multilingual reader when it is installed.
        if multi_reads(self.language_found) and multi_available():
            return True
        if self.language_found == "zh":
            from .vsr_zh import available
            return available()
        return self.language_found in (None, "en") and LIP_MODEL.exists()

    def _lips_allowed(self) -> bool:
        """English, Spanish, French, Arabic, and Chinese can be lip-read. A silent picture has no language yet, so the English reader can still run."""
        if self.language_found in ("zh", "es", "fr", "ar"):
            return self._lip_model_ready()
        return self.language_found in (None, "en") and LIP_MODEL.exists()

    def read_lips(self):
        """Start reading the picked lips."""
        if not self._do_faces():
            raise ValueError("face finding is off for this assessment")
        if not self.faces_done:
            raise ValueError("faces haven't been found yet")
        if not self._lip_model_ready():
            raise ValueError("lip-reading model not installed (run tools/setup_models.py)")
        if not self.selected:
            raise ValueError("pick a face first")
        if not self._lips_allowed():
            raise ValueError("lip reading is not available for this language")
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
        # Each seen stretch is cut at the footage assessed so far, and kept only when it is long enough.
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
        # Nothing new to read. Earlier lip words are kept when this call is only extending a stretch.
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
            widths = [face_width(track) for track in (self._track_by_id(track_id) for track_id in self.selected) if track]
            # A face narrower than the reading limit is named as too small.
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

        def crop_one(stretch_index, frame_index, rgb):
            """Cut the mouth patch for one frame of one lip stretch."""
            start, end = lip_stretches[stretch_index]
            affine_warp, smoothed_points = crop_transform(
                alignment_points[start:end], frame_index - start, average_face)
            # A frame whose warp could not be fitted keeps an empty patch.
            if affine_warp is not None:
                crops[stretch_index][frame_index - start] = crop_frame(rgb, affine_warp, smoothed_points)

        stored = None
        if self.frame_store is not None and not self.frame_store.failed:
            stored = self.frame_store.view()
            # A copy that stops before the last lip frame cannot supply every crop.
            if stored is not None and len(stored) < last_frame:
                stored = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = []
            # Frames come from the disk copy when it exists. Otherwise the file is decoded again.
            source = stored if stored is not None else (
                rgb for _, rgb in prefetch_frames(self.path, frames=self._iter_frames()))
            # Each frame up to the last lip frame is offered to a crop thread when it falls in a stretch.
            for frame_index, rgb in enumerate(source):
                self._check_stop()
                if frame_index >= last_frame:
                    break
                # Move to the stretch that holds this frame, if any.
                while stretch_index < len(lip_stretches) and frame_index >= lip_stretches[stretch_index][1]:
                    stretch_index += 1
                # Only frames inside a lip stretch are cropped.
                if stretch_index < len(lip_stretches) and lip_stretches[stretch_index][0] <= frame_index:
                    # A disk frame is read-only and can be reused. Copy it so the crop thread owns its pixels.
                    owned = np.array(rgb, copy=True) if stored is not None else rgb
                    pending.append(pool.submit(crop_one, stretch_index, frame_index, owned))
                # Keep a few crops in flight, and wait for the oldest before reading further.
                if len(pending) >= workers * 3:
                    pending.pop(0).result()
                if frame_index % 10 == 0:
                    self._set("Cropping the mouth", frame_index / last_frame)
            # Wait for the crops still in flight.
            for future in pending:
                future.result()

        self._set("Reading lips", 0.0)
        from .vsr_multi import available as multi_available, reads as multi_reads
        multilingual = multi_reads(self.language_found) and multi_available()
        chinese_fallback = self.language_found == "zh" and not multilingual
        separate_reader = multilingual or chinese_fallback
        fitted = True
        # Spanish, French, Arabic, and Chinese use their own reader. English uses the reader chosen in Advanced.
        if multilingual:
            reader = self.models.multi_lip_reader()
            reader.language = self.language_found
        elif chinese_fallback:
            reader = self.models.zh_lip_reader()
        else:
            reader, fitted, note = self.models.english_reader(self.sound_audio)
            if note and note not in self.notes:
                self.notes.append(note)
        lip_confidence = None if separate_reader or not fitted else self.models.lip_conf()
        use_av = (not separate_reader) and bool(getattr(reader, "needs_audio", False))
        if not separate_reader and not fitted:
            score_note = "These lip words use the decoder probability. The fitted lip scores stay with the default visual reader."
            if score_note not in self.notes:
                self.notes.append(score_note)
        total_frames = sum(end - start for start, end in lip_stretches)
        frames_done, lip_words = 0, list(kept_words)
        # A shared length already stops at the stretch. Whole file reads every stretch.
        lip_section = 0
        next_lip_at = 0.0
        # Each lip stretch is cropped already. The reader sees one window of that stretch at a time.
        for (start, end), mouth_crops in zip(lip_stretches, crops):
            stretch_frames = end - start
            seen_frames = np.flatnonzero(~np.isnan(mouth_opening[start:end]))
            # Mouth movement is scored only on the frames where the face was seen.
            if len(seen_frames):
                motion = speaking_score(
                    Track(id=-1, frames=seen_frames.tolist(),
                          mouth_open=mouth_opening[start:end][seen_frames].tolist()),
                    stretch_frames)
            else:
                motion = np.full(stretch_frames, np.nan)
            words = []
            # Each window of mouth patches is read, then its words are kept with the window number.
            for window_index, (window_start, window_end) in enumerate(split_windows(stretch_frames, motion)):
                self._check_stop()
                crops_here = mouth_crops[window_start:window_end]
                # An audio-visual reader also hears the sound that lines up with this window.
                if use_av:
                    from .asr import SR
                    sound_start = int(round((start + window_start) / FPS * SR))
                    sound_end = int(round((start + window_end) / FPS * SR))
                    heard = reader.recognise(
                        crops_here, self.sound_audio[sound_start:sound_end], start_seconds=window_start / FPS
                    )
                else:
                    heard = reader.recognise(crops_here, start_seconds=window_start / FPS)
                # Each word from this window keeps the window number for the confidence features.
                for word in heard:
                    word["window"] = window_index
                    words.append(word)
                frames_done += window_end - window_start
                reached = (start + window_end) / FPS
                label = "Reading lips" if not lip_section else f"Reading lips {clock(reached)}"
                self._set(label, frames_done / total_frames)
            # A stretch that produced words gets a confidence for each word.
            if words:
                features = vsr_word_features(words, face_seen[start:end], motion)
                probabilities = (lip_confidence.predict(features) if lip_confidence
                                 else [word["p_dec_mean"] for word in words])
                # Each word is moved from stretch time onto the file's timeline.
                for word, probability in zip(words, probabilities):
                    word_start = float(word["start"]) + start / FPS
                    word_end = float(word["end"]) + start / FPS
                    mid_frame = min(self.n_frames - 1, int(round((word_start + word_end) / 2 * FPS)))
                    record = {"word": word["word"], "start": word_start, "end": word_end,
                              "confidence": float(probability),
                              "confidence_raw": float(word["p_dec_mean"]), "source": "lips"}
                    # The face that owned the middle frame is named on the word.
                    if face_owner[mid_frame] >= 0:
                        record["face_track"] = int(face_owner[mid_frame])
                    lip_words.append(record)
            # A section length publishes the lip words read so far at each cut.
            if lip_section and end / FPS + 1e-6 >= next_lip_at:
                with self.lock:
                    self.lip_cache[cache_key] = list(lip_words)
                self._bump("words")
                self._bump("sel")
                # The next publish point moves forward by one section.
                while next_lip_at <= end / FPS + 1e-6:
                    next_lip_at += float(lip_section)
        with self.lock:
            self.lip_cache[cache_key] = lip_words
            self.notes = [note for note in self.notes if not note.startswith("Lip reading is off")]
        self._bump("words")
        self._bump("sel")

    # ---------------------------------------------------------------- faces and selection

    def _listed(self) -> list[Track]:
        """Tracks long enough to show in the review window."""
        return [track for track in self.tracks if len(track.frames) >= MIN_TRACK]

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
        short_tracks = [track for track in self.tracks if len(track.frames) < MIN_TRACK]
        groups: list[list[Track]] = []
        claimed: set[int] = set()
        # The longest tracks seed the groups, so a short piece joins the person it matches.
        for seed in listed:
            # A track already joined to an earlier seed is not the start of a new person.
            if seed.id in claimed:
                continue
            group = [seed]
            claimed.add(seed.id)
            used_frames = set(seed.frames)
            seed_x, seed_y, seed_width = self._track_place(seed)
            # Each later track joins this person when it sits in the same place and never shares a frame.
            for track in listed:
                if track.id in claimed:
                    continue
                center_x, center_y, width = self._track_place(track)
                same_place = np.hypot(center_x - seed_x, center_y - seed_y) < 1.5 * max(seed_width, width)
                similar_size = 0.5 < width / max(seed_width, 1e-6) < 2.0
                never_shared_a_frame = used_frames.isdisjoint(track.frames)
                if never_shared_a_frame and same_place and similar_size:
                    group.append(track)
                    claimed.add(track.id)
                    used_frames.update(track.frames)
            groups.append(group)

        joined = []
        id_map = {}
        # Each group becomes one track. A group of one is already that track.
        for group in groups:
            keeper = max(group, key=lambda track: len(track.frames))
            # Every piece of the group now points at the kept id.
            for track in group:
                id_map[track.id] = keeper.id
            # One piece needs no merge.
            if len(group) == 1:
                joined.append(keeper)
                continue
            merged = Track(id=keeper.id)
            seen_frames = set()
            order = sorted(
                (frame, piece_index, point_index)
                for piece_index, track in enumerate(group)
                for point_index, frame in enumerate(track.frames)
            )
            # Frames are copied in time order. The first piece to claim a frame keeps it.
            for frame, piece_index, point_index in order:
                if frame in seen_frames:
                    continue
                seen_frames.add(frame)
                piece = group[piece_index]
                merged.frames.append(frame)
                merged.points4.append(piece.points4[point_index])
                merged.mouth_open.append(piece.mouth_open[point_index])
                merged.boxes.append(piece.boxes[point_index])
                # The mesh is kept only when that piece stored one for this frame.
                if point_index < len(piece.mesh):
                    merged.mesh.append(piece.mesh[point_index])
            # The kept face takes a thumbnail from any piece when it has none of its own.
            if keeper.id not in self.thumbs:
                thumb = next((self.thumbs[track.id] for track in group if track.id in self.thumbs), None)
                if thumb:
                    self.thumbs[keeper.id] = thumb
            # The other pieces lose their thumbnails, and their focus area moves to the kept face.
            for track in group:
                if track.id != keeper.id:
                    self.thumbs.pop(track.id, None)
                    if track.id in self.areas and keeper.id not in self.areas:
                        self.areas[keeper.id] = self.areas.pop(track.id)
                    else:
                        self.areas.pop(track.id, None)
            joined.append(merged)
        self.tracks = joined + short_tracks
        self.selected = list(dict.fromkeys(id_map.get(track_id, track_id) for track_id in self.selected))
        self.face_speakers = {id_map.get(track_id, track_id): speaker
                              for track_id, speaker in self.face_speakers.items()}

    def _all_frames(self):
        """Every 25 fps frame, for matching a voice to the face that is talking.

        When the frame copy is on disk, the frames are read from that copy and
        are not all held in memory. Otherwise each frame is decoded into a list.
        """
        store = self.frame_store
        if store is not None and not store.failed:
            frames = store.view()
            if frames is not None and len(frames):
                return frames
        frames = []
        # Each decoded frame is kept, because the speaker match reads them by index.
        for _time_s, rgb in self._iter_frames():
            frames.append(rgb)
        return frames

    def _pin_speakers(self, audio: np.ndarray, choose: bool = True):
        """Group the words by voice, then link each voice to the face talking at that time.

        A face that is not linked stays in the list. The user can still pick it.
        """
        words = [word for word in self.audio_words if word.get("source", "audio") == "audio"]
        listed = self._listed()
        # Matching needs sound, words, and at least one listed face.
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
        except Exception as error:  # noqa: BLE001
            # A missing speaker model leaves the face list as the tracker found it.
            self.notes.append("Voices could not be matched to faces: " + str(error))
            return
        with self.lock:
            self.face_speakers = {track_id: speaker for speaker, track_id in links.items()}
            self.speaker_words = {}
            # Each labelled word adds one to that speaker's count.
            for label in labels:
                if label:
                    self.speaker_words[label] = self.speaker_words.get(label, 0) + 1
            self.speakers_pinned = True
            # Each sound word keeps its speaker, and the face linked to that speaker.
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
        # No listed face means there is nothing to pick.
        if not listed:
            return []

        if among is None:
            pinned = self._linked_face()
            # The face linked to the main voice is the default when that face is still listed.
            if pinned is not None and any(track.id == pinned for track in listed):
                return [pinned]
        main = max(listed, key=lambda track: len(track.frames))
        main_x, main_y, main_width = self._track_place(main)
        chosen, used_frames = [main], set(main.frames)
        # Other pieces of the same person join the face that was on screen longest.
        for track in sorted((track for track in listed if track is not main),
                            key=lambda track: -len(track.frames)):
            center_x, center_y, width = self._track_place(track)
            same_place = np.hypot(center_x - main_x, center_y - main_y) < 1.5 * max(main_width, width)
            similar_size = 0.5 < width / main_width < 2.0
            never_shared_a_frame = used_frames.isdisjoint(track.frames)
            if never_shared_a_frame and same_place and similar_size:
                chosen.append(track)
                used_frames.update(track.frames)
        return [track.id for track in sorted(chosen, key=lambda track: track.frames[0])]

    def _track_by_id(self, track_id: int) -> Track | None:
        """The tracked face with this id, or None."""
        return next((track for track in self.tracks if track.id == track_id), None)

    def _track_points(self, track_id: int):
        """(frames, points (k, 4, 2), mouth opening (k,)) for one face, corrections applied."""
        frame_count = self.n_frames
        # A face added by hand has points only on its keyframes. The frames between are filled in.
        if track_id in self.manual:
            keyframes = self.manual[track_id]
            keyframe_frames = np.array(sorted(keyframes))
            # One keyframe covers the whole file. Several cover from the first to the last.
            frames = np.arange(frame_count) if len(keyframe_frames) == 1 else np.arange(keyframe_frames[0], keyframe_frames[-1] + 1)
            stack = np.stack([keyframes[int(frame)] for frame in keyframe_frames])
            points = np.empty((len(frames), 4, 2))
            # Each of the 4 points is filled separately, one coordinate at a time.
            for point_index in range(4):
                # Fill this point's horizontal and vertical coordinates.
                for axis in range(2):
                    points[:, point_index, axis] = np.interp(frames, keyframe_frames, stack[:, point_index, axis])
            return frames, points, np.full(len(frames), np.nan)
        track = self._track_by_id(track_id)
        # A missing track, or one with no frames, has no points.
        if track is None or not track.frames:
            return np.array([], dtype=int), np.empty((0, 4, 2)), np.array([])
        frames = np.array(track.frames)
        points = np.stack(track.points4).astype(float)
        keyframes = self.keyframes.get(track_id)
        # A hand correction moves the tracker points, and fades out beyond the outermost keyframes.
        if keyframes:
            keyframe_frames = np.array(sorted(keyframes))
            delta = np.empty((len(keyframe_frames), 4, 2))
            # The correction on each keyframe is the difference from the tracker's own points.
            for point_index in range(4):
                # Measure this point's correction on the horizontal and vertical coordinates.
                for axis in range(2):
                    base = np.interp(keyframe_frames, frames, points[:, point_index, axis])
                    delta[:, point_index, axis] = np.array(
                        [keyframes[int(frame)][point_index, axis] for frame in keyframe_frames]) - base
            fade_frames = np.concatenate([[keyframe_frames[0] - FADE], keyframe_frames, [keyframe_frames[-1] + FADE]])
            points = points.copy()
            # Each point is moved by the correction, which is zero FADE frames outside the keyframes.
            for point_index in range(4):
                # Apply this point's correction on the horizontal and vertical coordinates.
                for axis in range(2):
                    fade_values = np.concatenate([[0.0], delta[:, point_index, axis], [0.0]])
                    points[:, point_index, axis] += np.interp(frames, fade_frames, fade_values)
        return frames, points, np.array(track.mouth_open)

    def _key(self) -> str:
        """Cache key for the current selection and any hand corrections."""
        selected_ids = [track_id for track_id in self.selected]
        corrections = {}
        # Each selected face contributes its hand corrections, rounded so a tiny move does not miss the cache.
        for track_id in selected_ids:
            keyframes = self.manual.get(track_id) or self.keyframes.get(track_id) or {}
            corrections[str(track_id)] = {
                str(frame): np.round(points, 1).tolist() for frame, points in sorted(keyframes.items())
            }
        # The audio-visual reader writes different words, so its cache is separate.
        heard = bool(getattr(self.models, "use_av", False)) and self.language_found not in ("zh", "es", "fr", "ar")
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
        # The same selection and the same corrections reuse the points already built.
        if self._selection_cache and self._selection_cache["key"] == key:
            return self._selection_cache
        frame_count = self.n_frames
        points = np.full((frame_count, 4, 2), np.nan)
        owner = np.full(frame_count, -1, dtype=np.int16)
        mouth_open = np.full(frame_count, np.nan)
        # Each selected face writes its points onto the frames it owns.
        for track_id in self.selected:
            frames, track_points, track_mouth = self._track_points(track_id)
            # A face with no frames adds nothing.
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
        # Seen frames are split wherever the gap is longer than GAP frames.
        if len(seen_frames):
            cuts = np.flatnonzero(np.diff(seen_frames) > GAP)
            starts = np.concatenate([[0], cuts + 1])
            ends = np.concatenate([cuts, [len(seen_frames) - 1]])
            # Each run of seen frames becomes an overlay stretch when it is long enough.
            for start_index, end_index in zip(starts, ends):
                start, end = int(seen_frames[start_index]), int(seen_frames[end_index]) + 1
                # A stretch long enough to show is kept. A short one is cleared.
                if end_index - start_index + 1 >= MIN_STRETCH:
                    stretches.append((start, end))
                    present = seen_frames[start_index:end_index + 1]
                    # Short gaps are filled for the overlay only. Lip reading does not use those frames.
                    if len(present) < end - start:
                        # Fill each missing frame of this point.
                        for point_index in range(4):
                            # Fill this point's horizontal and vertical coordinates.
                            for axis in range(2):
                                points[start:end, point_index, axis] = np.interp(
                                    np.arange(start, end), present, points[present, point_index, axis])
                else:
                    points[start:end] = np.nan
        # Lip reading uses only frames where the face was actually seen.
        lip_segments = []
        run_start = None
        previous = None
        # Consecutive seen frames form the stretches that lip reading uses. A gap ends a stretch.
        for frame in seen_frames:
            frame = int(frame)
            # A jump in the frame number closes the stretch that just ended.
            if previous is None or frame != previous + 1:
                if run_start is not None and previous - run_start + 1 >= MIN_STRETCH:
                    lip_segments.append((run_start, previous + 1))
                run_start = frame
            previous = frame
        # The last run is closed after the loop.
        if run_start is not None and previous - run_start + 1 >= MIN_STRETCH:
            lip_segments.append((run_start, previous + 1))
        selected_tracks = [self._track_by_id(track_id) for track_id in self.selected]
        widths = [face_width(track) for track in selected_tracks if track is not None]
        # A face narrower than the reading limit is shown, and is not lip-read.
        if widths and max(widths) < READ_FACE_PX:
            lip_segments = []
        quads = np.full((frame_count, 4, 2), np.nan)
        average_face = stable_reference()
        # Each overlay stretch gets the mouth-patch outline on every frame.
        for start, end in stretches:
            stretch_points = points[start:end]
            # Each frame of the stretch is warped, and the patch corners are stored.
            for offset in range(end - start):
                affine_warp, smoothed_points = crop_transform(stretch_points, offset, average_face)
                if affine_warp is not None:
                    quads[start + offset] = crop_quad(affine_warp, smoothed_points)
        inside = np.zeros(frame_count, dtype=bool)
        # Frames outside every overlay stretch keep no points.
        for start, end in stretches:
            inside[start:end] = True
        points[~inside] = np.nan
        self._selection_cache = {"key": key, "pts": points, "quads": quads, "owner": owner, "seen": seen,
                           "mouth_open": mouth_open, "segments": stretches, "lip_segments": lip_segments}
        return self._selection_cache

    def select(self, track_ids: list[int]):
        """Choose which listed faces to lip-read. Several ids can be pieces of one person."""
        with self.lock:
            valid = {track.id for track in self._listed()} | set(self.manual)
            self.selected = [int(track_id) for track_id in dict.fromkeys(track_ids) if int(track_id) in valid]
            self.user_picked = True
            self.rev["sel"] += 1
            self.rev["words"] += 1

    def set_keyframe(self, track_id: int, frame: int, points):
        """points: 4 [x, y] pairs, or None to remove the keyframe."""
        with self.lock:
            store = self.manual[track_id] if track_id in self.manual else self.keyframes.setdefault(track_id, {})
            # Clearing a keyframe removes those points. A manual face with none left is deleted.
            if points is None:
                store.pop(frame, None)
                if track_id in self.manual and not store:   # a manual face with no points left is gone
                    self.delete_manual(track_id)
                    return
            else:
                placed = np.array(points, dtype=float).reshape(4, 2)
                # Points that are not finite numbers cannot be drawn or cropped.
                if not np.all(np.isfinite(placed)):
                    raise ValueError("bad points")
                store[int(frame)] = placed
            self.rev["sel"] += 1
            self.rev["words"] += 1

    def clear_keyframes(self, track_id: int):
        """Remove every hand correction on one face. A manual face is deleted."""
        with self.lock:
            # A manual face exists only as its keyframes, so clearing them removes the face.
            if track_id in self.manual:
                self.delete_manual(track_id)
                return
            self.keyframes.pop(track_id, None)
            self.rev["sel"] += 1
            self.rev["words"] += 1

    def add_manual(self, frame: int, mouth_x: float, mouth_y: float) -> int:
        """A face the tracker missed, with its mouth at (mouth_x, mouth_y) on this frame."""
        with self.lock:
            if not self.faces_done:
                raise ValueError("still finding faces")
            average_face = stable_reference()
            eye_gaps = [np.linalg.norm(track.points4[len(track.points4) // 2][0] - track.points4[len(track.points4) // 2][1])
                        for track in self._listed()]
            target = float(np.median(eye_gaps)) if eye_gaps else 0.08 * self.width
            scale = target / np.linalg.norm(average_face[0] - average_face[1])
            points = (average_face - average_face[3]) * scale + np.array([mouth_x, mouth_y])
            track_id = max([MANUAL_BASE - 1, *self.manual]) + 1
            self.manual[track_id] = {int(frame): points}
            self.selected = [track_id]
            # The face list, the selection, and the words all change when a face is added.
            for part in ("faces", "sel", "words"):
                self.rev[part] += 1
            return track_id

    def delete_manual(self, track_id: int):
        """Remove a face that was added by hand."""
        with self.lock:
            self.manual.pop(track_id, None)
            self.selected = [selected_id for selected_id in self.selected if selected_id != track_id]
            # The face list, the selection, and the words all change when a face is removed.
            for part in ("faces", "sel", "words"):
                self.rev[part] += 1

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
            # Each listed track becomes one face the page can show.
            for track in self._listed():
                width = float(np.median([box[2] - box[0] for box in track.boxes]))
                faces.append({"id": track.id, "kind": "tracked", "first": track.frames[0], "last": track.frames[-1],
                              "count": len(track.frames), "thumb": track.id in self.thumbs, "width": round(width),
                              "small": width < SMALL_FACE_PX,
                              "area": list(self.areas[track.id]) if track.id in self.areas else None,
                              "speaker": self._face_speaker_label(track.id),
                              "speaking": self._face_speaking(track.id)})
            # Each face added by hand is listed after the tracked faces.
            for track_id, keyframes in sorted(self.manual.items()):
                keyframe_frames = sorted(keyframes)
                # One keyframe covers the whole file. Several cover from the first to the last.
                first, last = (0, self.n_frames - 1) if len(keyframe_frames) == 1 else (keyframe_frames[0], keyframe_frames[-1])
                faces.append({"id": track_id, "kind": "manual", "first": first, "last": last,
                              "count": last - first + 1, "thumb": False})
            return {"faces": faces, "n_frames": self.n_frames, "fps": FPS, "width": self.width,
                    "height": self.height, "mesh_scale": MESH_SCALE, **_mesh_edges()}

    def mesh_bytes(self, track_id: int) -> bytes:
        """Binary mesh for one tracked face.

        Layout: int32 frame count, then that many int32 frame numbers, then
        frame-count * 478 * 2 int16 coordinates. Coordinates are pixels * MESH_SCALE.
        """
        track = self._track_by_id(track_id)
        # A missing track, or one with no mesh, is sent as a zero frame count.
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
            selection = self._selection()
            keyframes = {}
            # Each selected face lists the frames where the user placed points.
            for track_id in self.selected:
                placed = self.manual.get(track_id) or self.keyframes.get(track_id) or {}
                keyframes[str(track_id)] = sorted(placed)
            return {"ids": list(self.selected), "n": self.n_frames,
                    "pts": _base64_array(selection["pts"], np.float32),
                    "quads": _base64_array(selection["quads"], np.float32),
                    "owner": _base64_array(selection["owner"], np.int16),
                    "segments": [list(stretch) for stretch in selection["segments"]],
                    "keyframes": keyframes, "lips_read": selection["key"] in self.lip_cache}

    def _lip_words(self) -> list[dict] | None:
        """Return the lip words for the current selection, when they have been read."""
        ready = self.faces_done or self.faces_ready
        return self.lip_cache.get(self._key()) if (ready and self.selected) else None

    def combined(self):
        """(words, mismatches) for the current selection."""
        lips = self._lip_words()
        # Lip words for these languages stay in the Lips row. Mixing them into the
        # sound transcript would replace usable sound words with a weaker reading.
        if self.language_found in ("zh", "es", "fr", "ar"):
            # With no sound words, the lip words are the only transcript.
            if lips and not self.audio_words:
                return lips, []
            return self.audio_words, []
        # English words from both sources are fused, then a shared suggestion may replace a word.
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
            """Return the words in the short keys the review page reads."""
            return [{"w": word["word"], "s": round(word["start"], 3), "e": round(word["end"], 3),
                     "c": _percent(word["confidence"]), "src": word["source"],
                     "ca": _percent(word.get("confidence_audio")),
                     "cl": _percent(word.get("confidence_lips")), "face": word.get("face_track")}
                    for word in words]

        with self.lock:
            lips = self._lip_words()
            words, mismatches = self.combined()
            return {"audio": view(self.audio_words), "lips": view(lips or []), "lips_read": lips is not None,
                    "combined": view(words), "regions": self.regions,
                    "english": [{"text": line["text"], "s": round(line["start"], 3), "e": round(line["end"], 3)}
                                for line in self.english],
                    "find": self._find_payload(words),
                    "mismatches": [{"start": mismatch["start"], "end": mismatch["end"],
                                    "agreement": _percent(mismatch["agreement"])}
                                   for mismatch in mismatches]}

    def _find_payload(self, words: list[dict]) -> dict:
        """Recompute the tagged matches for the Combined words written so far."""
        from .find_words import find_matches

        self.find_matches = find_matches(words, self.find_queries) if self.find_queries else []
        return {"queries": list(self.find_queries), "matches": list(self.find_matches)}

    def set_find(self, queries: list[str]) -> dict:
        """Keep the words to watch for, and return the matches in the Combined words."""
        from .find_words import clean_queries

        if not isinstance(queries, list) or any(not isinstance(item, str) for item in queries):
            raise ValueError("Find words needs a list of words or phrases.")
        with self.lock:
            self.find_queries = clean_queries(queries)
            words, _mismatches = self.combined()
            return self._find_payload(words)

    def crop_png(self, frame: int) -> bytes | None:
        """The mouth patch the lip reader would get for this frame, as it stands now."""
        import cv2

        with self.lock:
            if (not self.faces_done and not self.faces_ready) or not self.selected:
                return None
            selection = self._selection()
            stretch = next(((start, end) for start, end in selection["segments"] if start <= frame < end), None)
            # A frame outside every overlay stretch has no mouth patch.
            if stretch is None:
                return None
            start, end = stretch
            warp, smoothed_points = crop_transform(selection["pts"][start:end], frame - start, stable_reference())
        # A frame whose warp could not be fitted has no mouth patch.
        if warp is None:
            return None
        rgb = None
        # The disk copy is used when it holds this frame.
        if self.frame_store is not None and (self.frame_store.ready or self.frame_store.count):
            rgb = self.frame_store.frame(frame)
        if rgb is None:
            rgb = grab_frame(self.path, frame / FPS)
        if rgb is None:
            return None
        encoded_ok, encoded = cv2.imencode(".png", crop_frame(rgb, warp, smoothed_points))
        return encoded.tobytes() if encoded_ok else None

    def save(self, overwrite: bool = False) -> list[str]:
        """Write transcript, word list and quality file next to the video. Raises
        FileExistsError (args: the paths) rather than replace files this window didn't write."""
        from .outputs import WRITERS, write_all

        with self.lock:
            words, mismatches = self.combined()
            clash = [str(self.path.parent / f"{self.path.stem}{WRITERS[kind]}") for kind in ("txt", "jsonl", "quality")]
            english_path = self.path.parent / f"{self.path.stem}.en.txt"
            if self.english:
                clash.append(str(english_path))
            tags_path = self.path.parent / f"{self.path.stem}.tags.json"
            if self.find_queries:
                clash.append(str(tags_path))
            # A file this window did not write is left alone unless the user asks to replace it.
            clash = [path for path in clash if Path(path).exists() and path not in self.saved]
            if clash and not overwrite:
                raise FileExistsError(*clash)
            paths = write_all(self.path.parent, self.path.stem, ["txt", "jsonl", "quality"], words, self.regions, mismatches)
            if self.english:
                from .translate import write_english
                write_english(english_path, self.english)
                paths.append(english_path)
            if self.find_queries:
                found = self._find_payload(words)
                tags_path.write_text(json.dumps(found, ensure_ascii=False, indent=2) + "\n")
                paths.append(tags_path)
            self.saved = [str(path) for path in paths]
            return self.saved
