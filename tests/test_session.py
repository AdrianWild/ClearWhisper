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


def make(tmp_path, spans=((0, 100),), n=200) -> Session:
    s = Session(tmp_path / "clip.mp4", Models(), "en", tmp_path)
    for i, (a, b) in enumerate(spans):
        fr = list(range(a, b))
        s.tracks.append(Track(id=i, frames=fr, points4=[BASE.copy() for _ in fr], mouth_open=[0.02] * len(fr),
                              boxes=[(80, 80, 160, 170)] * len(fr)))
    s.n_frames, s.width, s.height, s.faces_done = n, 320, 240, True
    return s


def test_selection_covers_only_where_the_face_is(tmp_path):
    s = make(tmp_path)
    s.select([0])
    sel = s._selection()
    assert sel["segments"] == [(0, 100)]
    assert sel["lip_segments"] == [(0, 100)]
    assert not np.isnan(sel["quads"][50]).any() and np.isnan(sel["quads"][150]).all()
    q = sel["quads"][50]  # the patch outline surrounds the mouth point
    assert q[:, 0].min() < 120 < q[:, 0].max() and q[:, 1].min() < 150 < q[:, 1].max()


def test_two_pieces_of_one_person_and_gap_bridging(tmp_path):
    s = make(tmp_path, spans=((0, 60), (70, 130), (180, 185)))
    s.select([0, 1, 2])
    sel = s._selection()
    assert sel["segments"] == [(0, 130)]              # 10-frame gap bridged, 5-frame piece too short
    assert sel["lip_segments"] == [(0, 60), (70, 130)]  # lip reading does not fill the gap
    assert sel["owner"][65] == -1 and not np.isnan(sel["pts"][65]).any()
    assert np.isnan(sel["pts"][182]).all()


def test_correction_carries_and_fades(tmp_path):
    s = make(tmp_path)
    s.select([0])
    s.set_keyframe(0, 50, (BASE + [10, 0]).tolist())
    p = s._selection()["pts"]
    assert p[50, 3, 0] == pytest.approx(130)
    assert p[50 + FADE // 5, 3, 0] == pytest.approx(128)
    assert p[50 + FADE, 3, 0] == pytest.approx(120) and p[0, 3, 0] == pytest.approx(120)
    s.set_keyframe(0, 80, (BASE + [20, 0]).tolist())
    assert s._selection()["pts"][65, 3, 0] == pytest.approx(135)   # halfway between the two
    s.set_keyframe(0, 50, None)
    s.clear_keyframes(0)
    assert s._selection()["pts"][65, 3, 0] == pytest.approx(120)


def test_changing_the_choice_changes_the_lip_cache_key(tmp_path):
    s = make(tmp_path)
    s.select([0])
    k0 = s._key()
    s.lip_cache[k0] = [{"word": "hi", "start": 1.0, "end": 1.2, "confidence": 0.5, "source": "lips"}]
    assert s.words_payload()["lips_read"]
    s.set_keyframe(0, 10, (BASE + 3).tolist())
    assert not s.words_payload()["lips_read"]
    s.set_keyframe(0, 10, None)
    assert s.words_payload()["lips"][0]["c"] == 50.0


def test_hand_placed_face(tmp_path):
    s = make(tmp_path)
    tid = s.add_manual(20, 200.0, 120.0)
    assert tid == MANUAL_BASE and s.selected == [tid]
    sel = s._selection()
    assert sel["segments"] == [(0, 200)]                             # one point set: whole file
    assert sel["pts"][150, 3] == pytest.approx([200, 120])
    assert np.linalg.norm(sel["pts"][0, 0] - sel["pts"][0, 1]) == pytest.approx(40)   # sized like the tracked face
    s.set_keyframe(tid, 120, (s.manual[tid][20] + [50, 0]).tolist())
    sel = s._selection()
    assert sel["segments"] == [(20, 121)] and sel["pts"][70, 3, 0] == pytest.approx(225)
    s.clear_keyframes(tid)
    assert tid not in s.manual and s.selected == []


def test_save_does_not_replace_other_files_unasked(tmp_path):
    s = make(tmp_path)
    s.audio_words = [{"word": "hello", "start": 0.0, "end": 0.4, "confidence": 0.9, "source": "audio"}]
    (tmp_path / "clip.txt").write_text("reference\n")
    with pytest.raises(FileExistsError):
        s.save()
    assert (tmp_path / "clip.txt").read_text() == "reference\n"
    s.save(overwrite=True)
    assert (tmp_path / "clip.txt").read_text() == "hello\n"
    s.save()                                                         # its own files: no question


def test_frame_store_returns_the_same_frames_as_a_fresh_decode(tmp_path):
    from cwlib.face import read_frames
    from cwlib.frames import FrameStore

    clip = Path(__file__).resolve().parent.parent / "data" / "raw" / "ami_shots" / "meeting-closeup.mp4"
    if not clip.is_file():
        pytest.skip("meeting clip is not in this checkout")
    store = FrameStore(tmp_path)
    store.begin()
    decoded = []
    for _, rgb in read_frames(clip):
        decoded.append(rgb.copy())
        assert store.append(rgb)
    assert store.finish()
    stored = [rgb for _, rgb in store]
    assert len(stored) == len(decoded)
    assert all(np.array_equal(a, b) for a, b in zip(stored, decoded))
    assert np.array_equal(store.frame(0), decoded[0])


def test_frame_store_can_be_read_before_the_copy_is_finished(tmp_path):
    from cwlib.face import read_frames
    from cwlib.frames import FrameStore

    clip = Path(__file__).resolve().parent.parent / "data" / "raw" / "ami_shots" / "meeting-closeup.mp4"
    if not clip.is_file():
        pytest.skip("meeting clip is not in this checkout")
    store = FrameStore(tmp_path)
    store.begin()
    first = None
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
    from cwlib.asr import load_audio
    from cwlib.quality import speech_mask, speech_timestamps

    clip = Path(__file__).resolve().parent.parent / "data" / "audio_tests" / "docs_speech.wav"
    if not clip.is_file():
        pytest.skip("speech clip is not in this checkout")
    audio = load_audio(clip)
    first = speech_timestamps(audio)
    second = speech_timestamps(audio)
    assert first is second
    assert speech_mask(audio).shape[0] >= 1


def test_spectrogram_shape_and_peak():
    t = np.arange(16000) / 16000
    img, dt = spectrogram(np.sin(2 * np.pi * 2000 * t).astype(np.float32))
    assert img.shape[0] == 257 and dt == 0.01 and abs(img.shape[1] - 100) <= 2
    assert abs(int(img[:, 50].argmax()) - 64) <= 1                   # 2 kHz of 8 kHz -> row 64 of 256


def test_broken_tracks_of_one_person_become_one_face(tmp_path):
    s = make(tmp_path, spans=((0, 40), (50, 100)))
    s._join_broken_tracks()
    listed = s._listed()
    assert len(listed) == 1
    assert listed[0].frames[0] == 0 and listed[0].frames[-1] == 99
    assert len(listed[0].frames) == 90


def test_two_people_in_different_places_stay_two_faces(tmp_path):
    s = make(tmp_path, spans=((0, 80), (0, 80)))
    s.tracks[1].boxes = [(220, 80, 300, 170)] * 80
    s._join_broken_tracks()
    assert len(s._listed()) == 2


def test_the_main_voice_selects_its_linked_face(tmp_path):
    s = make(tmp_path, spans=((0, 40), (0, 80)))
    s.tracks[1].boxes = [(220, 80, 300, 170)] * 80
    s.speakers_pinned = True
    s.face_speakers = {1: "S1", 0: "S2"}
    s.speaker_words = {"S1": 12, "S2": 4}
    assert s._default_selection() == [1]
    assert s._face_speaker_label(1) == "S1"
    assert s._face_speaking(0) is True
    assert s._face_speaking(1) is True


def test_one_face_split_into_several_voices_is_not_given_a_speaker_id(tmp_path):
    s = make(tmp_path)
    s.speakers_pinned = True
    s.face_speakers = {0: "S2"}
    s.speaker_words = {"S1": 7, "S2": 6, "S3": 5}
    assert s._face_speaker_label(0) is None
    assert s._face_speaking(0) is None
    assert s._default_selection() == [0]


def test_default_choice_joins_pieces_of_the_same_face_only(tmp_path):
    s = make(tmp_path, spans=((0, 40), (50, 150), (60, 90)))    # 0 and 1: same place, never together; 2 overlaps 1
    assert s._default_selection() == [0, 1]
    s.tracks[0].boxes = [(250, 80, 330, 170)] * 40              # now somewhere else: a different person
    assert s._default_selection() == [1]


def test_faces_can_be_shown_before_tracking_finishes(tmp_path):
    s = make(tmp_path)
    s.faces_done = False
    s.faces_ready = True
    s.select([0])
    payload = s.selection_payload()
    assert payload["ids"] == [0] and payload["n"] == 200
    s.faces_ready = False
    assert s.selection_payload() == {"ids": [], "n": 0}


def test_small_faces_are_flagged_and_focus_area_is_checked(tmp_path):
    s = make(tmp_path, spans=((0, 100), (0, 100)))
    s.tracks[1].boxes = [(200, 80, 228, 115)] * 100                 # 28 px wide
    faces = {f["id"]: f for f in s.faces_payload()["faces"]}
    assert faces[0]["small"] is False and faces[0]["width"] == 80
    assert faces[1]["small"] is True and faces[1]["width"] == 28
    s.select([1])
    assert s._selection()["lip_segments"] == []                      # 28 px is too small to lip-read
    with pytest.raises(ValueError):
        s.focus(10, 10, 30, 30)                                      # far too small an area


def test_seen_stretches_stop_at_a_missing_frame():
    from cwlib.face import seen_stretches

    frames = list(range(0, 20)) + list(range(21, 40))
    track = Track(id=0, frames=frames, points4=[BASE.copy() for _ in frames],
                  mouth_open=[0.02] * len(frames), boxes=[(80, 80, 160, 170)] * len(frames))
    assert seen_stretches(track) == [(0, 20), (20, 39)]


def test_join_broken_tracks_keeps_two_people_apart():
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
