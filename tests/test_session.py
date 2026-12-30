"""Review-window session logic (cwlib/session.py): choosing faces, corrections, saving.
No recognition models needed; uses the average-face file for the mouth patch outline."""
from pathlib import Path

import numpy as np
import pytest

from cwlib.face import MEAN_FACE, Track
from cwlib.pipeline import Models
from cwlib.session import FADE, MANUAL_BASE, Session, spectrogram

pytestmark = pytest.mark.skipif(not MEAN_FACE.exists(), reason="average-face file not installed")

BASE = np.array([[100.0, 100.0], [140.0, 100.0], [120.0, 125.0], [120.0, 150.0]])


def make(tmp_path, spans=((0, 100),), frame_count=200) -> Session:
    """Return a session with one tracked face for each span of frames."""
    session = Session(tmp_path / "clip.mp4", Models(), "en", tmp_path)
    # Add one track for each span, using the same mouth points on every frame.
    for track_id, (start, end) in enumerate(spans):
        frames = list(range(start, end))
        session.tracks.append(Track(id=track_id, frames=frames, points4=[BASE.copy() for _ in frames],
                                    mouth_open=[0.02] * len(frames),
                                    boxes=[(80, 80, 160, 170)] * len(frames)))
    session.n_frames, session.width, session.height, session.faces_done = frame_count, 320, 240, True
    return session


def test_selection_covers_only_where_the_face_is(tmp_path):
    """The selection covers the frames where the face is seen, and the patch surrounds the mouth."""
    session = make(tmp_path)
    session.select([0])
    selection = session._selection()
    assert selection["segments"] == [(0, 100)]
    assert selection["lip_segments"] == [(0, 100)]
    assert not np.isnan(selection["quads"][50]).any() and np.isnan(selection["quads"][150]).all()
    quad = selection["quads"][50]  # the patch outline surrounds the mouth point
    assert quad[:, 0].min() < 120 < quad[:, 0].max() and quad[:, 1].min() < 150 < quad[:, 1].max()


def test_two_pieces_of_one_person_and_gap_bridging(tmp_path):
    """A short gap is bridged for the face, a short piece is dropped, and lip reading does not fill the gap."""
    session = make(tmp_path, spans=((0, 60), (70, 130), (180, 185)))
    session.select([0, 1, 2])
    selection = session._selection()
    assert selection["segments"] == [(0, 130)]              # 10-frame gap bridged, 5-frame piece too short
    assert selection["lip_segments"] == [(0, 60), (70, 130)]  # lip reading does not fill the gap
    assert selection["owner"][65] == -1 and not np.isnan(selection["pts"][65]).any()
    assert np.isnan(selection["pts"][182]).all()


def test_correction_carries_and_fades(tmp_path):
    """A correction moves the mouth point, fades back, and is cleared."""
    session = make(tmp_path)
    session.select([0])
    session.set_keyframe(0, 50, (BASE + [10, 0]).tolist())
    points = session._selection()["pts"]
    assert points[50, 3, 0] == pytest.approx(130)
    assert points[50 + FADE // 5, 3, 0] == pytest.approx(128)
    assert points[50 + FADE, 3, 0] == pytest.approx(120) and points[0, 3, 0] == pytest.approx(120)
    session.set_keyframe(0, 80, (BASE + [20, 0]).tolist())
    assert session._selection()["pts"][65, 3, 0] == pytest.approx(135)   # halfway between the two
    session.set_keyframe(0, 50, None)
    session.clear_keyframes(0)
    assert session._selection()["pts"][65, 3, 0] == pytest.approx(120)


def test_changing_the_choice_changes_the_lip_cache_key(tmp_path):
    """A correction changes the lip cache key, and undoing it brings the cached words back."""
    session = make(tmp_path)
    session.select([0])
    cache_key = session._key()
    session.lip_cache[cache_key] = [{"word": "hi", "start": 1.0, "end": 1.2, "confidence": 0.5, "source": "lips"}]
    assert session.words_payload()["lips_read"]
    session.set_keyframe(0, 10, (BASE + 3).tolist())
    assert not session.words_payload()["lips_read"]
    session.set_keyframe(0, 10, None)
    assert session.words_payload()["lips"][0]["c"] == 50.0


def test_hand_placed_face(tmp_path):
    """A hand-placed face covers the file, is sized like the tracked face, and can be cleared."""
    session = make(tmp_path)
    track_id = session.add_manual(20, 200.0, 120.0)
    assert track_id == MANUAL_BASE and session.selected == [track_id]
    selection = session._selection()
    assert selection["segments"] == [(0, 200)]                             # one point set: whole file
    assert selection["pts"][150, 3] == pytest.approx([200, 120])
    assert np.linalg.norm(selection["pts"][0, 0] - selection["pts"][0, 1]) == pytest.approx(40)   # sized like the tracked face
    session.set_keyframe(track_id, 120, (session.manual[track_id][20] + [50, 0]).tolist())
    selection = session._selection()
    assert selection["segments"] == [(20, 121)] and selection["pts"][70, 3, 0] == pytest.approx(225)
    session.clear_keyframes(track_id)
    assert track_id not in session.manual and session.selected == []


def test_find_words_are_saved_with_the_transcript(tmp_path):
    """Find words tags a Combined match, and Save files writes those tags."""
    session = make(tmp_path)
    session.audio_words = [
        {"word": "the", "start": 0.0, "end": 0.2, "confidence": 0.9, "source": "audio"},
        {"word": "fact", "start": 0.2, "end": 0.5, "confidence": 0.8, "source": "audio"},
    ]
    found = session.set_find(["fact"])
    assert found["matches"][0]["text"] == "fact"
    session.save()
    saved = (tmp_path / "clip.tags.json").read_text()
    assert '"query": "fact"' in saved


def test_save_does_not_replace_other_files_unasked(tmp_path):
    """Saving refuses to replace a file it did not write, unless overwrite is asked for."""
    session = make(tmp_path)
    session.audio_words = [{"word": "hello", "start": 0.0, "end": 0.4, "confidence": 0.9, "source": "audio"}]
    (tmp_path / "clip.txt").write_text("reference\n")
    with pytest.raises(FileExistsError):
        session.save()
    assert (tmp_path / "clip.txt").read_text() == "reference\n"
    session.save(overwrite=True)
    assert (tmp_path / "clip.txt").read_text() == "hello\n"
    session.save()                                                         # its own files: no question


def test_frame_store_returns_the_same_frames_as_a_fresh_decode(tmp_path):
    """The disk copy returns the same frames as a fresh decode."""
    from cwlib.face import read_frames
    from cwlib.frames import FrameStore

    clip = Path(__file__).resolve().parent.parent / "data" / "raw" / "ami_shots" / "meeting-closeup.mp4"
    # The meeting clip is needed for this check.
    if not clip.is_file():
        pytest.skip("meeting clip is not in this checkout")
    store = FrameStore(tmp_path)
    store.begin()
    decoded = []
    # Store each decoded frame and keep a copy to compare.
    for _, rgb in read_frames(clip):
        decoded.append(rgb.copy())
        assert store.append(rgb)
    assert store.finish()
    stored = [rgb for _, rgb in store]
    assert len(stored) == len(decoded)
    assert all(np.array_equal(stored_frame, decoded_frame) for stored_frame, decoded_frame in zip(stored, decoded))
    assert np.array_equal(store.frame(0), decoded[0])


def test_frame_store_can_be_read_before_the_copy_is_finished(tmp_path):
    """A frame already written can be read before the copy is finished."""
    from cwlib.face import read_frames
    from cwlib.frames import FrameStore

    clip = Path(__file__).resolve().parent.parent / "data" / "raw" / "ami_shots" / "meeting-closeup.mp4"
    # The meeting clip is needed for this check.
    if not clip.is_file():
        pytest.skip("meeting clip is not in this checkout")
    store = FrameStore(tmp_path)
    store.begin()
    first = None
    # Read the first stored frame, then stop before the copy is finished.
    for index, (_, rgb) in enumerate(read_frames(clip)):
        assert store.append(rgb)
        if index == 0:
            first = rgb.copy()
            # A later stretch can read frames already written, before the file ends.
            assert store.count == 1
            assert np.array_equal(store.frame(0), first)
            break
    assert first is not None
    store.abort()


def test_quality_speech_scan_is_reused_for_the_same_sound():
    """The speech scan of the same sound is reused."""
    from cwlib.asr import load_audio
    from cwlib.quality import speech_mask, speech_timestamps

    clip = Path(__file__).resolve().parent.parent / "data" / "audio_tests" / "docs_speech.wav"
    # The speech clip is needed for this check.
    if not clip.is_file():
        pytest.skip("speech clip is not in this checkout")
    audio = load_audio(clip)
    first = speech_timestamps(audio)
    second = speech_timestamps(audio)
    assert first is second
    assert speech_mask(audio).shape[0] >= 1


def test_spectrogram_shape_and_peak():
    """A 2 kHz tone lands on the expected spectrogram row, and the time step is 10 ms."""
    times = np.arange(16000) / 16000
    image, seconds_per_column = spectrogram(np.sin(2 * np.pi * 2000 * times).astype(np.float32))
    assert image.shape[0] == 257 and seconds_per_column == 0.01 and abs(image.shape[1] - 100) <= 2
    assert abs(int(image[:, 50].argmax()) - 64) <= 1                   # 2 kHz of 8 kHz -> row 64 of 256


def test_broken_tracks_of_one_person_become_one_face(tmp_path):
    """Two pieces of one person, with a short gap, become one listed face."""
    session = make(tmp_path, spans=((0, 40), (50, 100)))
    session._join_broken_tracks()
    listed = session._listed()
    assert len(listed) == 1
    assert listed[0].frames[0] == 0 and listed[0].frames[-1] == 99
    assert len(listed[0].frames) == 90


def test_two_people_in_different_places_stay_two_faces(tmp_path):
    """Two faces in different places stay two listed faces."""
    session = make(tmp_path, spans=((0, 80), (0, 80)))
    session.tracks[1].boxes = [(220, 80, 300, 170)] * 80
    session._join_broken_tracks()
    assert len(session._listed()) == 2


def test_the_main_voice_selects_its_linked_face(tmp_path):
    """The voice with the most words selects its linked face, and both faces are marked as speaking."""
    session = make(tmp_path, spans=((0, 40), (0, 80)))
    session.tracks[1].boxes = [(220, 80, 300, 170)] * 80
    session.speakers_pinned = True
    session.face_speakers = {1: "S1", 0: "S2"}
    session.speaker_words = {"S1": 12, "S2": 4}
    assert session._default_selection() == [1]
    assert session._face_speaker_label(1) == "S1"
    assert session._face_speaking(0) is True
    assert session._face_speaking(1) is True


def test_one_face_split_into_several_voices_is_not_given_a_speaker_id(tmp_path):
    """One face linked to a minor voice is not given that speaker, and it is still the default choice."""
    session = make(tmp_path)
    session.speakers_pinned = True
    session.face_speakers = {0: "S2"}
    session.speaker_words = {"S1": 7, "S2": 6, "S3": 5}
    assert session._face_speaker_label(0) is None
    assert session._face_speaking(0) is None
    assert session._default_selection() == [0]


def test_default_choice_joins_pieces_of_the_same_face_only(tmp_path):
    """The default choice joins pieces of the same face, and leaves a face that has moved."""
    session = make(tmp_path, spans=((0, 40), (50, 150), (60, 90)))    # 0 and 1: same place, never together; 2 overlaps 1
    assert session._default_selection() == [0, 1]
    session.tracks[0].boxes = [(250, 80, 330, 170)] * 40              # now somewhere else: a different person
    assert session._default_selection() == [1]


def test_faces_can_be_shown_before_tracking_finishes(tmp_path):
    """A selection can be shown once faces are ready, and is empty before that."""
    session = make(tmp_path)
    session.faces_done = False
    session.faces_ready = True
    session.select([0])
    payload = session.selection_payload()
    assert payload["ids"] == [0] and payload["n"] == 200
    session.faces_ready = False
    assert session.selection_payload() == {"ids": [], "n": 0}


def test_small_faces_are_flagged_and_focus_area_is_checked(tmp_path):
    """A small face is flagged and is not lip-read, and a focus area that is too small is refused."""
    session = make(tmp_path, spans=((0, 100), (0, 100)))
    session.tracks[1].boxes = [(200, 80, 228, 115)] * 100                 # 28 px wide
    faces = {face["id"]: face for face in session.faces_payload()["faces"]}
    assert faces[0]["small"] is False and faces[0]["width"] == 80
    assert faces[1]["small"] is True and faces[1]["width"] == 28
    session.select([1])
    assert session._selection()["lip_segments"] == []                      # 28 px is too small to lip-read
    with pytest.raises(ValueError):
        session.focus(10, 10, 30, 30)                                      # far too small an area


def test_seen_stretches_stop_at_a_missing_frame():
    """A missing frame splits the frames where the face was seen into two stretches."""
    from cwlib.face import seen_stretches

    frames = list(range(0, 20)) + list(range(21, 40))
    track = Track(id=0, frames=frames, points4=[BASE.copy() for _ in frames],
                  mouth_open=[0.02] * len(frames), boxes=[(80, 80, 160, 170)] * len(frames))
    assert seen_stretches(track) == [(0, 20), (20, 39)]


def test_join_broken_tracks_keeps_two_people_apart():
    """Joining broken tracks keeps two people apart, and joins a small face that shifted."""
    from cwlib.face import join_broken_tracks

    first = Track(id=0, frames=list(range(0, 40)), points4=[BASE.copy() for _ in range(40)],
                  mouth_open=[0.02] * 40, boxes=[(80, 80, 160, 170)] * 40)
    second = Track(id=1, frames=list(range(50, 100)), points4=[BASE.copy() for _ in range(50)],
                   mouth_open=[0.02] * 50, boxes=[(82, 80, 162, 170)] * 50)
    other = Track(id=2, frames=list(range(0, 80)), points4=[BASE.copy() for _ in range(80)],
                  mouth_open=[0.02] * 80, boxes=[(220, 80, 300, 170)] * 80)
    joined = join_broken_tracks([first, second, other])
    assert len(joined) == 2
    assert max(len(track.frames) for track in joined) == 90
    moved = Track(id=3, frames=list(range(50, 90)), points4=[BASE.copy() for _ in range(40)],
                  mouth_open=[0.02] * 40, boxes=[(110, 100, 138, 140)] * 40)  # 28 px, shifted by about one width
    first_small = Track(id=4, frames=list(range(0, 40)), points4=[BASE.copy() for _ in range(40)],
                        mouth_open=[0.02] * 40, boxes=[(80, 80, 108, 120)] * 40)
    assert len(join_broken_tracks([first_small, moved])) == 1
