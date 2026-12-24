"""Fast tests for logic that doesn't need the large models. Run: .venv/bin/python -m pytest tests -q"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cwlib.align import ctc_viterbi  # noqa: E402
from cwlib.languages import UNAVAILABLE, get, uses_shipped_whisper, whisper_code  # noqa: E402
from cwlib.asr import transcribe  # noqa: E402
from cwlib.light_asd import face_crops, mfcc  # noqa: E402
from cwlib.confidence import ConfidenceModel  # noqa: E402
from cwlib.fusion import fuse  # noqa: E402
from cwlib.outputs import cues, write_all  # noqa: E402
from cwlib.vsr import span_words, split_windows  # noqa: E402
from cwlib.vsr_zh import _span  # noqa: E402
from cwlib.reference import cancel_reference  # noqa: E402
from cwlib.sections import clean_sections, section_spans, word_in_span  # noqa: E402
from tools.eval_confidence import align_correct, ece, norm_tokens  # noqa: E402
from tools.eval_french import french_tokens  # noqa: E402
from tools.eval_language import char_tokens, word_tokens  # noqa: E402


def W(word, s, e, c, src="audio"):
    return {"word": word, "start": s, "end": e, "confidence": c, "source": src}


# --- CTC alignment ---------------------------------------------------------

def test_ctc_viterbi_follows_peaks():
    T, V, blank = 12, 4, 0
    logp = np.full((T, V), np.log(0.01))
    logp[:, blank] = np.log(0.97)
    for t, tok in [(2, 1), (6, 2), (9, 3)]:
        logp[t] = np.log(0.01)
        logp[t, tok] = np.log(0.97)
    path = ctc_viterbi(logp, [1, 2, 3], blank)
    label_frames = {s // 2: f for f, s in path if s % 2 == 1}
    assert label_frames == {0: 2, 1: 6, 2: 9}


def test_ctc_viterbi_repeated_tokens_need_blank():
    logp = np.log(np.full((3, 2), 0.5))
    assert ctc_viterbi(logp, [1, 1], 0) is not None  # 1, blank, 1 fits in 3 frames
    assert ctc_viterbi(np.log(np.full((2, 2), 0.5)), [1, 1], 0) is None  # needs 3 frames


# --- scoring helpers --------------------------------------------------------

def test_norm_tokens_digits_and_letters():
    assert norm_tokens("Bin blue at F2 now.") == ["bin", "blue", "at", "f", "two", "now"]
    assert norm_tokens("It's 20") == ["it's", "20"]


def test_french_tokens_keep_accents_and_join_apostrophes():
    assert french_tokens("L'usage, à côté.") == ["l'usage", "à", "côté"]
    assert french_tokens("l 'usage") == french_tokens("l'usage")
    assert french_tokens("trente") != french_tokens("30")


def test_review_window_names_the_company_and_languages():
    page = (ROOT / "ui" / "index.html").read_text()
    assert "by ECLECTIC DESIGNS Inc." in page
    assert 'id="brandLogo"' in page and 'id="langSel"' in page
    assert "st.language" in page and '$("langSel").value = st.language' in page
    assert 'st.language === "zh"' in page
    for group in ("Also on the shipped model", "Korean and Japanese", "Manipuri",
                  "Tibetan", "Near Tibet", "Mongolian languages"):
        assert f'<optgroup label="{group}">' in page
    for name in ("English", "Arabic", "Chinese", "French", "Hindi", "Russian", "Spanish",
                 "South Korean", "North Korean", "Japanese", "Manipuri",
                 "Tibetan, Lhasa", "Tibetan, Amdo", "Tibetan, Kham", "Tibetan, Shigatse",
                 "Balti", "Dzongkha", "Ladakhi", "Sherpa",
                 "Mongolian, Khalkha", "Mongolian, Chakhar", "Buryat", "Kalmyk"):
        assert f">{name}</option>" in page
    assert (ROOT / "ui" / "eclectic-logo.png").is_file()
    assert 'id="secLength"' in page
    assert "Use these settings" in page and "Assess this file again" in page
    assert '$("advApply").disabled = false' in page
    assert 'id="stepSound"' in page and 'id="stepFaces"' in page and 'id="stepLips"' in page
    assert 'id="stepTranslate"' in page and 'id="english"' in page
    for label in ("Whole file", "15 seconds", "30 seconds", "60 seconds", "120 seconds"):
        assert label in page or "SECTION_CHOICES" in page


def test_section_lengths_split_a_file_and_keep_the_word_on_the_cut():
    assert section_spans(70, 0) == [(0.0, 70.0)]
    assert section_spans(20, 30) == [(0.0, 20.0)]
    assert section_spans(70, 30) == [(0.0, 30.0), (30.0, 60.0), (60.0, 70.0)]
    # Midpoint 30.1 belongs to the later section, so the cut does not keep both copies.
    word = {"start": 29.8, "end": 30.4}
    assert word_in_span(word, 0.0, 30.0, False) is False
    assert word_in_span(word, 30.0, 60.0, False) is True
    assert clean_sections({"length": 30}) == {"length": 30, "sound": True, "faces": True, "lips": True, "translate": True}
    assert clean_sections({}) == {"length": 0, "sound": True, "faces": True, "lips": True, "translate": True}
    assert clean_sections({"sound": 15, "faces": 15, "lips": 15}) == {"length": 15, "sound": True, "faces": True, "lips": True, "translate": True}
    assert clean_sections({"length": 0, "sound": True, "faces": False, "lips": True}) == {
        "length": 0, "sound": True, "faces": False, "lips": False, "translate": True}
    assert clean_sections({"length": 0, "sound": False, "faces": True, "lips": True, "translate": True}) == {
        "length": 0, "sound": False, "faces": True, "lips": True, "translate": False}
    with pytest.raises(ValueError):
        clean_sections({"length": 7})
    with pytest.raises(ValueError):
        clean_sections({"sound": 30, "faces": 15, "lips": 60})
    with pytest.raises(ValueError):
        clean_sections({"length": 0, "sound": False, "faces": False, "lips": False})


def test_new_languages_route_to_the_right_recognizer():
    assert whisper_code("ko") == "ko" and whisper_code("kp") == "ko" and whisper_code("ja") == "ja"
    assert uses_shipped_whisper("ko") and uses_shipped_whisper("ja") and uses_shipped_whisper("en")
    assert not uses_shipped_whisper("mn") and get("mn").repo.endswith("whisper-small-mn-v2")
    assert get("bft").whisper_lang == "ur"
    assert get("mni").backend == "meitei" and get("mni").repo.endswith("meiteilon-stt")
    assert get("khg").note.startswith("Kham")
    assert "Bishnupriya Manipuri" in UNAVAILABLE and "Zangskari" in UNAVAILABLE


def test_english_translation_follows_the_transcript_script():
    from cwlib.translate import phrases, skip_note, source_code, translate_words

    assert source_code("es") == "spa_Latn" and source_code("ko") == "kor_Hang"
    assert source_code("dzo") == "dzo_Tibt" and source_code("adx") == "bod_Tibt"
    assert source_code("mvf") == "khk_Cyrl" and source_code("en") is None
    assert source_code("mni") is None and "Meitei Mayek" in skip_note("mni")
    assert source_code("bxr") is None and "phonetic" in skip_note("bxr")
    assert source_code("xsr") is None and "Devanagari" in skip_note("xsr")
    assert source_code("bft") is None and source_code("lbj") is None and source_code("xal") is None
    words = [
        {"word": "hola", "start": 0.0, "end": 0.4},
        {"word": "mundo", "start": 0.5, "end": 0.9},
        {"word": "adiós", "start": 2.0, "end": 2.4},
    ]
    grouped = phrases(words)
    assert [item["text"] for item in grouped] == ["hola mundo", "adiós"]

    def stop():
        raise RuntimeError("stop")

    try:
        translate_words(words, "es", stopped=stop)
    except RuntimeError as e:
        assert str(e) == "stop"
    else:
        raise AssertionError("translation continued after it was asked to stop")

    seen = []
    reused = [
        {"text": "hello world", "source": "hola mundo", "start": 0.0, "end": 0.9},
        {"text": "goodbye", "source": "adiós", "start": 2.0, "end": 2.4},
    ]
    again = translate_words(words, "es", reused, progress=seen.append)
    assert [item["text"] for item in again] == ["hello world", "goodbye"]
    assert seen == [0.0, 0.5, 1.0]


def test_language_tokens_keep_script_and_chinese_characters():
    assert word_tokens("El niño está aquí.") == ["el", "niño", "está", "aquí"]
    assert word_tokens("Это проверка.") == ["это", "проверка"]
    assert word_tokens("هذا اختبار.") == ["هذا", "اختبار"]
    assert word_tokens("यह जाँच है।") == ["यह", "जाँच", "है"]
    assert char_tokens("你好，世界。") == ["你", "好", "世", "界"]


def test_align_correct_marks_substitutions():
    flags, errs, n = align_correct(["the", "cat", "sat"], "the dog sat")
    assert flags == [True, False, True] and errs == 1 and n == 3


def test_ece_perfect_and_bad():
    y = np.array([1, 1, 0, 0], dtype=float)
    assert ece(np.array([1.0, 1.0, 0.0, 0.0]), y) == pytest.approx(0.0)
    assert ece(np.array([0.95, 0.95, 0.95, 0.95]), y) > 0.4


def test_confidence_model_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=400) > 0).astype(float)
    m = ConfidenceModel.fit(X, y, features=["a", "b", "c"])
    m.save(tmp_path / "m.json")
    m2 = ConfidenceModel.load(tmp_path / "m.json", ["a", "b", "c"])
    assert np.allclose(m.predict(X[:5]), m2.predict(X[:5]))
    with pytest.raises(ValueError):
        ConfidenceModel.load(tmp_path / "m.json", ["x"])


# --- fusion -----------------------------------------------------------------

GOOD = [{"start": 0, "end": 10, "label": "audio_good"}]
POOR = [{"start": 0, "end": 10, "label": "audio_poor"}]


def test_fusion_agreement_raises_confidence():
    words, _ = fuse([W("hello", 1.0, 1.4, 0.6)], [W("hello", 1.05, 1.35, 0.5, "lips")], GOOD)
    assert len(words) == 1 and words[0]["source"] == "both"
    assert words[0]["confidence"] == pytest.approx(1 - 0.4 * 0.5)


def test_fusion_keeps_audio_when_sound_is_good():
    words, _ = fuse([W("cat", 1.0, 1.3, 0.3)], [W("hat", 1.0, 1.3, 0.95, "lips")], GOOD)
    assert [w["word"] for w in words] == ["cat"]


def test_fusion_poor_stretch_uses_more_reliable_source():
    audio = [W("a", 1.0, 1.2, 0.2), W("b", 2.0, 2.2, 0.3)]
    lips = [W("x", 1.0, 1.2, 0.8, "lips"), W("y", 2.0, 2.2, 0.7, "lips")]
    words, _ = fuse(audio, lips, POOR)
    assert [w["word"] for w in words] == ["x", "y"] and all(w["source"] == "lips" for w in words)
    words, _ = fuse([W("a", 1.0, 1.2, 0.9)], [W("x", 1.0, 1.2, 0.6, "lips")], POOR)
    assert [w["word"] for w in words] == ["a"]


def test_sync_check_flags_sustained_disagreement_only():
    audio = [W(f"a{i}", i * 0.5, i * 0.5 + 0.3, 0.9) for i in range(120)]
    same = [W(f"a{i}", i * 0.5, i * 0.5 + 0.3, 0.6, "lips") for i in range(120)]
    other = [W(f"z{i}", i * 0.5, i * 0.5 + 0.3, 0.6, "lips") for i in range(120)]
    assert fuse(audio, same, GOOD)[1] == []
    flags = fuse(audio, other, GOOD)[1]
    assert len(flags) == 1 and flags[0]["kind"] == "low_agreement" and flags[0]["agreement"] == 0


# --- lip timing / windows -----------------------------------------------------

def test_span_words_never_overlap():
    ws = [{"spike_start": 1.0, "spike_end": 1.04}, {"spike_start": 1.1, "spike_end": 1.14},
          {"spike_start": 2.0, "spike_end": 2.04}]
    span_words(ws, 3.0, lead=0.1, tail=0.25)
    for a, b in zip(ws, ws[1:]):
        assert a["end"] <= b["start"] + 1e-9
    assert ws[0]["start"] == pytest.approx(0.9)
    assert ws[2]["end"] == pytest.approx(2.29)


def test_split_windows_covers_everything_once():
    motion = np.random.default_rng(1).random(1000)
    wins = split_windows(1000, motion)
    assert wins[0][0] == 0 and wins[-1][1] == 1000
    assert all(a[1] == b[0] for a, b in zip(wins, wins[1:]))
    assert all(b - a <= 300 for a, b in wins)


# --- outputs ------------------------------------------------------------------

def test_cues_break_on_pause_and_speaker():
    ws = [dict(W("a", 0, 0.2, 0.9), speaker="S1"), dict(W("b", 0.3, 0.5, 0.9), speaker="S1"),
          dict(W("c", 2.0, 2.2, 0.9), speaker="S1"), dict(W("d", 2.3, 2.5, 0.9), speaker="S2")]
    assert [[w["word"] for w in c] for c in cues(ws)] == [["a", "b"], ["c"], ["d"]]


def test_low_confidence_suggestion_needs_both_sources():
    from cwlib.choose import choose

    words = [{"word": "great", "start": 1.0, "end": 1.3, "confidence": 0.4,
              "alternates": [{"word": "red", "source": "audio", "rank": 2}]}]
    lips = [{"word": "red", "start": 1.0, "end": 1.3, "confidence": 0.3}]
    out = choose(words, lips)
    assert out[0]["word"] == "great"
    assert out[0]["suggested"] == "red"
    sure = choose([dict(words[0], confidence=0.9)], lips)
    assert "suggested" not in sure[0]


def test_alternates_attach_to_the_aligned_word():
    from cwlib.nbest import attach_alternates

    words = [{"word": "been"}, {"word": "right"}, {"word": "now"}]
    attach_alternates(words, ["been right now", "pin rate now", "been read now"], "audio")
    assert {"word": "pin", "source": "audio", "rank": 2} in words[0]["alternates"]
    assert {"word": "rate", "source": "audio", "rank": 2} in words[1]["alternates"]
    assert "alternates" not in words[2]


def test_visualvoice_stays_unavailable_without_weights(tmp_path, monkeypatch):
    from cwlib import separate
    monkeypatch.setattr(separate, "REPO", tmp_path / "missing-repo")
    monkeypatch.setattr(separate, "WEIGHTS", tmp_path / "missing-weights")
    assert separate.available() is False


def test_light_asd_features_match_the_demo_shapes():
    audio = np.zeros(16000, dtype=np.float32)
    audio[1000:4000] = 0.2
    feat = mfcc(audio)
    assert feat.shape[1] == 13
    assert 95 <= feat.shape[0] <= 105
    frame = np.full((80, 80, 3), 40, dtype=np.uint8)
    frame[20:60, 20:60] = 180
    crops = face_crops([frame] * 4, np.array([[20, 20, 60, 60]] * 4, dtype=float))
    assert crops.shape == (4, 112, 112)
    assert crops.dtype == np.uint8
    assert crops.max() > crops.min()


def test_write_all_formats(tmp_path):
    ws = [W("Hello", 0.5, 0.9, 0.91), W("world.", 1.0, 1.4, 0.42, "lips")]
    regions = [{"start": 0, "end": 2, "label": "audio_poor"}]
    mism = [{"kind": "low_agreement", "start": 0.0, "end": 30.0, "agreement": 0.03}]
    paths = write_all(tmp_path, "clip", ["txt", "jsonl", "quality", "vtt", "srt", "ctm"], ws, regions, mism)
    assert all(p.exists() for p in paths)
    rec = [json.loads(line) for line in (tmp_path / "clip.words.jsonl").read_text().splitlines()]
    assert rec[1] == {"word": "world.", "start": 1.0, "end": 1.4, "confidence": 42.0, "source": "lips"}
    vtt = (tmp_path / "clip.vtt").read_text()
    assert vtt.startswith("WEBVTT") and "00:00:00.500 --> 00:00:01.400" in vtt and "<00:00:01.000>world." in vtt
    assert "00:00:00,500 --> 00:00:01,400" in (tmp_path / "clip.srt").read_text()
    assert (tmp_path / "clip.ctm").read_text().splitlines()[0] == "clip 1 0.500 0.400 Hello 0.910"
    q = [json.loads(line) for line in (tmp_path / "clip.quality.jsonl").read_text().splitlines()]
    assert q[1] == {"type": "mismatch", "kind": "low_agreement", "start": 0.0, "end": 30.0, "agreement": 3.0}


def test_transcribe_reports_progress_as_segments_finish():
    class Word:
        def __init__(self):
            self.word, self.start, self.end, self.probability = "hi", 0.0, 0.4, 0.9

    class Seg:
        def __init__(self, start, end):
            self.start, self.end, self.text = start, end, "hi"
            self.avg_logprob, self.no_speech_prob, self.compression_ratio = -0.1, 0.01, 1.0
            self.words = [Word()]

    class Info:
        language, language_probability = "en", 1.0

    class Model:
        def transcribe(self, audio, **kwargs):
            def segments():
                yield Seg(0.0, 0.8)
                yield Seg(0.8, 1.6)
            return segments(), Info()

    seen = []
    audio = np.zeros(32000, dtype=np.float32)  # 2 seconds at 16 kHz
    segs, info = transcribe(Model(), audio, "en", progress=seen.append)
    assert info.language == "en" and len(segs) == 2
    assert seen[0] == 0.0 and seen[-1] == 1.0
    assert seen[1] == pytest.approx(0.4) and seen[2] == pytest.approx(0.8)


def _room(x, delay, gain=0.7):
    y = np.zeros(len(x) + delay + 120, dtype=np.float32)
    y[delay:delay + len(x)] += gain * x
    y[delay + 40:delay + 40 + len(x)] += 0.25 * gain * x
    y[delay + 90:delay + 90 + len(x)] += 0.12 * gain * x
    return y


def _music(n, sr=16000):
    sig = np.zeros(n, dtype=np.float32)
    freqs = [220, 277, 330, 262, 196, 247, 294]
    step = sr // 2
    for i, f in enumerate(freqs * 6):
        a = i * step
        b = min(n, a + step)
        if a >= n:
            break
        tt = np.arange(b - a) / sr
        env = np.hanning(max(2, b - a))[:b - a]
        sig[a:b] += (0.4 * np.sin(2 * np.pi * f * tt) + 0.2 * np.sin(2 * np.pi * 2 * f * tt)) * env
    return sig


def _hvac(n, seed, sr=16000):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, n).astype(np.float32)
    noise = np.convolve(noise, np.ones(32, dtype=np.float32) / 32, mode="same").astype(np.float32)
    t = np.arange(n) / sr
    return (0.6 * noise + 0.4 * np.sin(2 * np.pi * 120 * t) + 0.2 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)


def _speech_like(n, sr=16000):
    rng = np.random.default_rng(4)
    t = np.arange(n) / sr
    voiced = (0.3 * np.sin(2 * np.pi * 140 * t) + 0.15 * np.sin(2 * np.pi * 280 * t)).astype(np.float32)
    voiced *= (0.55 + 0.45 * np.sin(2 * np.pi * 3 * t)).astype(np.float32)
    return voiced + 0.02 * rng.normal(0, 1, n).astype(np.float32)


def test_music_reference_locks_and_a_missing_song_does_not():
    sr = 16000
    speech = _speech_like(sr * 4)
    song = _music(len(speech) + sr)
    heard = _room(song, delay=int(0.35 * sr))[:len(speech)]
    mix = (speech / np.std(speech) + heard / np.std(heard)).astype(np.float32)
    cancelled, info = cancel_reference(mix, song, kind="music")
    assert info["used"]
    assert abs(info["lag_seconds"] - 0.35) < 0.02
    assert np.std(cancelled) < np.std(mix)
    _same, missing = cancel_reference(speech, song, kind="music")
    assert not missing["used"]


def test_noise_reference_needs_the_same_hvac_run():
    sr = 16000
    speech = _speech_like(sr * 4)
    air = _hvac(len(speech) + sr, 1)
    heard = _room(air, delay=int(0.12 * sr), gain=0.8)[:len(speech)]
    mix = (speech / np.std(speech) + heard / np.std(heard)).astype(np.float32)
    cancelled, info = cancel_reference(mix, air, kind="noise")
    assert info["used"]
    assert abs(info["lag_seconds"] - 0.12) < 0.02
    assert np.std(cancelled) < np.std(mix)
    _same, other = cancel_reference(mix, _hvac(len(air), 99), kind="noise")
    assert not other["used"]


def test_chinese_lip_words_keep_their_characters():
    words = [
        {"word": "大家", "spike_start": 0.20, "spike_end": 0.28, "timed": True},
        {"word": "好", "spike_start": 0.40, "spike_end": 0.48, "timed": True},
    ]
    _span(words, 1.0)
    assert [w["word"] for w in words] == ["大家", "好"]
    assert words[0]["start"] < words[0]["end"] <= words[1]["start"]
