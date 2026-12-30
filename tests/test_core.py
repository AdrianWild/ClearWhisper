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
from cwlib.languages import UNAVAILABLE, get, uses_shipped_whisper, whisper_code, whisper_size_for  # noqa: E402
from cwlib.asr import transcribe  # noqa: E402
from cwlib.light_asd import face_crops, mfcc  # noqa: E402
from cwlib.confidence import ConfidenceModel  # noqa: E402
from cwlib.find_words import find_matches  # noqa: E402
from cwlib.fusion import fuse  # noqa: E402
from cwlib.outputs import cues, write_all  # noqa: E402
from cwlib.vsr import span_words, split_windows  # noqa: E402
from cwlib.vsr_zh import _span  # noqa: E402
from cwlib.vsr_multi import _group_tokens, reads  # noqa: E402
from cwlib.reference import cancel_reference  # noqa: E402
from cwlib.sections import clean_sections, section_spans, word_in_span  # noqa: E402
from tools.eval_confidence import align_correct, ece, norm_tokens  # noqa: E402
from tools.eval_french import french_tokens  # noqa: E402
from tools.eval_language import char_tokens, word_tokens  # noqa: E402


def word_record(word, start, end, confidence, source="audio"):
    """Return one transcript word with its times, confidence, and source."""
    return {"word": word, "start": start, "end": end, "confidence": confidence, "source": source}


# --- CTC alignment ---------------------------------------------------------

def test_ctc_viterbi_follows_peaks():
    """The alignment path lands on the frames where each token peaks."""
    frame_count, vocab_size, blank = 12, 4, 0
    log_probs = np.full((frame_count, vocab_size), np.log(0.01))
    log_probs[:, blank] = np.log(0.97)
    # Put one peak on each token's frame.
    for frame_index, token in [(2, 1), (6, 2), (9, 3)]:
        log_probs[frame_index] = np.log(0.01)
        log_probs[frame_index, token] = np.log(0.97)
    path = ctc_viterbi(log_probs, [1, 2, 3], blank)
    label_frames = {state // 2: frame for frame, state in path if state % 2 == 1}
    assert label_frames == {0: 2, 1: 6, 2: 9}


def test_ctc_viterbi_repeated_tokens_need_blank():
    """Two copies of one token need a blank frame between them."""
    log_probs = np.log(np.full((3, 2), 0.5))
    assert ctc_viterbi(log_probs, [1, 1], 0) is not None  # 1, blank, 1 fits in 3 frames
    assert ctc_viterbi(np.log(np.full((2, 2), 0.5)), [1, 1], 0) is None  # needs 3 frames


# --- scoring helpers --------------------------------------------------------

def test_norm_tokens_digits_and_letters():
    """Digits and letters are split the way the word scorer expects."""
    assert norm_tokens("Bin blue at F2 now.") == ["bin", "blue", "at", "f", "two", "now"]
    assert norm_tokens("It's 20") == ["it's", "20"]


def test_french_tokens_keep_accents_and_join_apostrophes():
    """French tokens keep accents and join an apostrophe to its word."""
    assert french_tokens("L'usage, à côté.") == ["l'usage", "à", "côté"]
    assert french_tokens("l 'usage") == french_tokens("l'usage")
    assert french_tokens("trente") != french_tokens("30")


def test_review_window_names_the_company_and_languages():
    """The review page names the company, the language menu, and the step controls."""
    page = (ROOT / "ui" / "index.html").read_text()
    assert "by ECLECTIC DESIGNS Inc." in page
    assert 'id="brandLogo"' in page and 'id="langSel"' in page
    assert "state.language" in page and 'byId("langSel").value = state.language' in page
    assert '["en", "zh", "es", "fr", "ar"].includes(state.language)' in page
    # Each language group is an option group on the page.
    for group in ("Also on Whisper", "Hindi", "Korean and Japanese", "Manipuri",
                  "Tibetan", "Near Tibet", "Mongolian languages"):
        assert f'<optgroup label="{group}">' in page
    # Each supported language is an option on the page.
    for name in ("English", "Arabic", "Chinese", "French", "Hindi", "Russian", "Spanish",
                 "South Korean", "North Korean", "Japanese", "Manipuri",
                 "Tibetan, Lhasa", "Tibetan, Amdo", "Tibetan, Kham", "Tibetan, Shigatse",
                 "Balti", "Dzongkha", "Ladakhi", "Sherpa",
                 "Mongolian, Khalkha", "Mongolian, Chakhar", "Buryat", "Kalmyk"):
        assert f">{name}</option>" in page
    assert (ROOT / "ui" / "eclectic-logo.png").is_file()
    assert 'id="secLength"' in page
    assert 'id="helpBtn"' in page and 'id="helpDlg"' in page
    assert 'id="helpLanguages"' in page and "These languages get an English line" in page
    assert "clearwhisper.py" in page and "clearwhisper_ui.py" in page
    assert "Use these settings" in page and "Assess this file again" in page
    assert 'byId("advApply").disabled = false' in page
    assert 'id="stepSound"' in page and 'id="stepFaces"' in page and 'id="stepLips"' in page
    assert 'id="stepTranslate"' in page and 'id="english"' in page
    assert 'id="specScheme"' in page and 'value="viridis" selected' in page
    assert "clearwhisper-spec-scheme" in page and "Viridis is the default" in page
    assert 'id="advTip"' in page and 'id="weightHint"' not in page
    assert "Hover a control, or tap it once, to read what it does." in page
    assert "Hover a control in Advanced, or tap it once, to read what it does." in page
    assert 'id="findBtn"' in page and 'id="findDlg"' in page
    # Each section length is offered on the page.
    for label in ("Whole file", "15 seconds", "30 seconds", "60 seconds", "120 seconds"):
        assert label in page or "SECTION_CHOICES" in page


def test_section_lengths_split_a_file_and_keep_the_word_on_the_cut():
    """A file is split into the chosen length, and a word on the cut stays in one section."""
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
    """Each added language is sent to the recognizer that can read it."""
    assert whisper_code("ko") == "ko" and whisper_code("kp") == "ko" and whisper_code("ja") == "ja"
    assert uses_shipped_whisper("ko") and uses_shipped_whisper("ja") and uses_shipped_whisper("en")
    assert uses_shipped_whisper("ar") and whisper_size_for("ar") == "large-v3-turbo"
    assert whisper_size_for("ar", "large-v3") == "large-v3" and whisper_size_for("en") == "small"
    assert not uses_shipped_whisper("hi") and get("hi").repo.endswith("whisper-small-vaani-hindi")
    assert get("hi").stable_decode is True
    assert not uses_shipped_whisper("mn") and get("mn").repo.endswith("whisper-small-mn-v2")
    assert get("bft").whisper_lang == "ur"
    assert get("mni").backend == "meitei" and get("mni").repo.endswith("meiteilon-stt")
    assert get("khg").note.startswith("Kham")
    assert "Bishnupriya Manipuri" in UNAVAILABLE and "Zangskari" in UNAVAILABLE


def test_english_translation_follows_the_transcript_script():
    """Translation uses the transcript script, groups nearby words, and stops when asked."""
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
        """Ask the translation to stop."""
        raise RuntimeError("stop")

    try:
        translate_words(words, "es", stopped=stop)
    except RuntimeError as error:
        assert str(error) == "stop"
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


def test_specialist_whisper_can_use_the_rest_of_the_window():
    """A fine-tune is asked for the rest of the window, and the usual limit is restored."""
    from cwlib.specialist import _use_full_whisper_window

    class FakeModel:
        """A stand-in model that reports the length it was asked to generate."""

        max_length = 448

        def generate_with_fallback(self, encoder_output, prompt, tokenizer, options):
            """Return the length this call was given."""
            return self.max_length

    model = FakeModel()
    _use_full_whisper_window(model)
    asked = model.generate_with_fallback(None, [1, 2, 3, 4], None, None)
    # CTranslate2 keeps half of max_length, so 886 leaves 443 new tokens
    # after a 4-token prompt, and position 448 stays free for alignment.
    assert asked == 886
    assert model.max_length == 448


def test_tibetan_segment_keeps_words_when_whisper_returns_none():
    """A Tibetan segment with no word times still gets its syllables, and a broken character is dropped."""
    from cwlib.specialist import _keep_whisper_words

    kept = _keep_whisper_words([{
        "start": 0.0, "end": 2.0, "text": "བཀྲ་ཤིས་\ufffd",
        "avg_logprob": -0.2, "no_speech_prob": 0.0, "compression_ratio": 1.0,
        "words": [],
    }])
    assert kept[0]["text"] == "བཀྲ་ཤིས་"
    assert [word["word"] for word in kept[0]["words"]] == ["བཀྲ", "ཤིས"]


def test_language_tokens_keep_script_and_chinese_characters():
    """Word tokens keep the script, and Chinese tokens are single characters."""
    assert word_tokens("El niño está aquí.") == ["el", "niño", "está", "aquí"]
    assert word_tokens("Это проверка.") == ["это", "проверка"]
    assert word_tokens("هذا اختبار.") == ["هذا", "اختبار"]
    assert word_tokens("यह जाँच है।") == ["यह", "जाँच", "है"]
    assert char_tokens("你好，世界。") == ["你", "好", "世", "界"]


def test_align_correct_marks_substitutions():
    """A substituted word is marked wrong, and the error count matches."""
    flags, errors, reference_words = align_correct(["the", "cat", "sat"], "the dog sat")
    assert flags == [True, False, True] and errors == 1 and reference_words == 3


def test_ece_perfect_and_bad():
    """A perfect confidence score is zero, and a flat high score is far from zero."""
    correct = np.array([1, 1, 0, 0], dtype=float)
    assert ece(np.array([1.0, 1.0, 0.0, 0.0]), correct) == pytest.approx(0.0)
    assert ece(np.array([0.95, 0.95, 0.95, 0.95]), correct) > 0.4


def test_confidence_model_roundtrip(tmp_path):
    """A saved confidence model gives the same scores when it is loaded again."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(400, 3))
    correct = (features[:, 0] + 0.3 * rng.normal(size=400) > 0).astype(float)
    model = ConfidenceModel.fit(features, correct, features=["a", "b", "c"])
    model.save(tmp_path / "m.json")
    loaded = ConfidenceModel.load(tmp_path / "m.json", ["a", "b", "c"])
    assert np.allclose(model.predict(features[:5]), loaded.predict(features[:5]))
    with pytest.raises(ValueError):
        ConfidenceModel.load(tmp_path / "m.json", ["x"])


# --- fusion -----------------------------------------------------------------

GOOD = [{"start": 0, "end": 10, "label": "audio_good"}]
POOR = [{"start": 0, "end": 10, "label": "audio_poor"}]


def test_fusion_agreement_raises_confidence():
    """When sound and lips agree, the fused word is marked both and its confidence rises."""
    words, _ = fuse([word_record("hello", 1.0, 1.4, 0.6)], [word_record("hello", 1.05, 1.35, 0.5, "lips")], GOOD)
    assert len(words) == 1 and words[0]["source"] == "both"
    assert words[0]["confidence"] == pytest.approx(1 - 0.4 * 0.5)


def test_fusion_keeps_audio_when_sound_is_good():
    """When the sound is good, the sound word is kept even if the lips are surer of another word."""
    words, _ = fuse([word_record("cat", 1.0, 1.3, 0.3)], [word_record("hat", 1.0, 1.3, 0.95, "lips")], GOOD)
    assert [word["word"] for word in words] == ["cat"]


def test_fusion_poor_stretch_uses_more_reliable_source():
    """On a poor stretch, the more reliable source is kept."""
    audio = [word_record("a", 1.0, 1.2, 0.2), word_record("b", 2.0, 2.2, 0.3)]
    lips = [word_record("x", 1.0, 1.2, 0.8, "lips"), word_record("y", 2.0, 2.2, 0.7, "lips")]
    words, _ = fuse(audio, lips, POOR)
    assert [word["word"] for word in words] == ["x", "y"] and all(word["source"] == "lips" for word in words)
    words, _ = fuse([word_record("a", 1.0, 1.2, 0.9)], [word_record("x", 1.0, 1.2, 0.6, "lips")], POOR)
    assert [word["word"] for word in words] == ["a"]


def test_sync_check_flags_sustained_disagreement_only():
    """A long disagreement is flagged. Agreement throughout is not."""
    audio = [word_record(f"a{index}", index * 0.5, index * 0.5 + 0.3, 0.9) for index in range(120)]
    same = [word_record(f"a{index}", index * 0.5, index * 0.5 + 0.3, 0.6, "lips") for index in range(120)]
    other = [word_record(f"z{index}", index * 0.5, index * 0.5 + 0.3, 0.6, "lips") for index in range(120)]
    assert fuse(audio, same, GOOD)[1] == []
    flags = fuse(audio, other, GOOD)[1]
    assert len(flags) == 1 and flags[0]["kind"] == "low_agreement" and flags[0]["agreement"] == 0


# --- lip timing / windows -----------------------------------------------------

def test_span_words_never_overlap():
    """Lip word spans stay in order and do not overlap."""
    words = [{"spike_start": 1.0, "spike_end": 1.04}, {"spike_start": 1.1, "spike_end": 1.14},
             {"spike_start": 2.0, "spike_end": 2.04}]
    span_words(words, 3.0, start_lead=0.1, end_tail=0.25)
    # Each word ends no later than the next word starts.
    for earlier, later in zip(words, words[1:]):
        assert earlier["end"] <= later["start"] + 1e-9
    assert words[0]["start"] == pytest.approx(0.9)
    assert words[2]["end"] == pytest.approx(2.29)


def test_split_windows_covers_everything_once():
    """The lip-reading windows cover every frame once, and none is longer than 300 frames."""
    motion = np.random.default_rng(1).random(1000)
    windows = split_windows(1000, motion)
    assert windows[0][0] == 0 and windows[-1][1] == 1000
    assert all(earlier[1] == later[0] for earlier, later in zip(windows, windows[1:]))
    assert all(end - start <= 300 for start, end in windows)


# --- outputs ------------------------------------------------------------------

def test_cues_break_on_pause_and_speaker():
    """A subtitle cue ends at a pause and when the speaker changes."""
    words = [dict(word_record("a", 0, 0.2, 0.9), speaker="S1"), dict(word_record("b", 0.3, 0.5, 0.9), speaker="S1"),
             dict(word_record("c", 2.0, 2.2, 0.9), speaker="S1"), dict(word_record("d", 2.3, 2.5, 0.9), speaker="S2")]
    assert [[word["word"] for word in cue] for cue in cues(words)] == [["a", "b"], ["c"], ["d"]]


def test_low_confidence_suggestion_needs_both_sources():
    """A low-confidence word gets a suggestion only when the lips offer the same alternate."""
    from cwlib.choose import choose

    words = [{"word": "great", "start": 1.0, "end": 1.3, "confidence": 0.4,
              "alternates": [{"word": "red", "source": "audio", "rank": 2}]}]
    lips = [{"word": "red", "start": 1.0, "end": 1.3, "confidence": 0.3}]
    chosen = choose(words, lips)
    assert chosen[0]["word"] == "great"
    assert chosen[0]["suggested"] == "red"
    sure = choose([dict(words[0], confidence=0.9)], lips)
    assert "suggested" not in sure[0]


def test_alternates_attach_to_the_aligned_word():
    """Alternate words are attached to the transcript word they line up with."""
    from cwlib.nbest import attach_alternates

    words = [{"word": "been"}, {"word": "right"}, {"word": "now"}]
    attach_alternates(words, ["been right now", "pin rate now", "been read now"], "audio")
    assert {"word": "pin", "source": "audio", "rank": 2} in words[0]["alternates"]
    assert {"word": "rate", "source": "audio", "rank": 2} in words[1]["alternates"]
    assert "alternates" not in words[2]


def test_visualvoice_stays_unavailable_without_weights(tmp_path, monkeypatch):
    """VisualVoice reports itself unavailable when its repository or weights are missing."""
    from cwlib import separate
    monkeypatch.setattr(separate, "REPO", tmp_path / "missing-repo")
    monkeypatch.setattr(separate, "WEIGHTS", tmp_path / "missing-weights")
    assert separate.available() is False


def test_light_asd_features_match_the_demo_shapes():
    """The speaker-model features have the shapes the demo expects."""
    audio = np.zeros(16000, dtype=np.float32)
    audio[1000:4000] = 0.2
    features = mfcc(audio)
    assert features.shape[1] == 13
    assert 95 <= features.shape[0] <= 105
    frame = np.full((80, 80, 3), 40, dtype=np.uint8)
    frame[20:60, 20:60] = 180
    crops = face_crops([frame] * 4, np.array([[20, 20, 60, 60]] * 4, dtype=float))
    assert crops.shape == (4, 112, 112)
    assert crops.dtype == np.uint8
    assert crops.max() > crops.min()


def test_write_all_formats(tmp_path):
    """Every output format is written, and the word and quality records match the words."""
    words = [word_record("Hello", 0.5, 0.9, 0.91), word_record("world.", 1.0, 1.4, 0.42, "lips")]
    regions = [{"start": 0, "end": 2, "label": "audio_poor"}]
    mismatches = [{"kind": "low_agreement", "start": 0.0, "end": 30.0, "agreement": 0.03}]
    paths = write_all(tmp_path, "clip", ["txt", "jsonl", "quality", "vtt", "srt", "ctm"], words, regions, mismatches)
    # Every written path exists.
    assert all(path.exists() for path in paths)
    records = [json.loads(line) for line in (tmp_path / "clip.words.jsonl").read_text().splitlines()]
    assert records[1] == {"word": "world.", "start": 1.0, "end": 1.4, "confidence": 42.0, "source": "lips"}
    vtt = (tmp_path / "clip.vtt").read_text()
    assert vtt.startswith("WEBVTT") and "00:00:00.500 --> 00:00:01.400" in vtt and "<00:00:01.000>world." in vtt
    assert "00:00:00,500 --> 00:00:01,400" in (tmp_path / "clip.srt").read_text()
    assert (tmp_path / "clip.ctm").read_text().splitlines()[0] == "clip 1 0.500 0.400 Hello 0.910"
    quality = [json.loads(line) for line in (tmp_path / "clip.quality.jsonl").read_text().splitlines()]
    assert quality[1] == {"type": "mismatch", "kind": "low_agreement", "start": 0.0, "end": 30.0, "agreement": 3.0}


def test_transcribe_reports_progress_as_segments_finish():
    """Transcription reports progress as each segment finishes."""
    class Word:
        """One recognised word."""

        def __init__(self):
            """Set the word, its times, and its probability."""
            self.word, self.start, self.end, self.probability = "hi", 0.0, 0.4, 0.9

    class Seg:
        """One recognised segment."""

        def __init__(self, start, end):
            """Set the segment times and its one word."""
            self.start, self.end, self.text = start, end, "hi"
            self.avg_logprob, self.no_speech_prob, self.compression_ratio = -0.1, 0.01, 1.0
            self.words = [Word()]

    class Info:
        """The recognised language."""

        language, language_probability = "en", 1.0

    class Model:
        """A speech model that yields two segments."""

        def transcribe(self, audio, **kwargs):
            """Return two segments and the language info."""
            def segments():
                """Yield the two segments in order."""
                yield Seg(0.0, 0.8)
                yield Seg(0.8, 1.6)
            return segments(), Info()

    seen = []
    audio = np.zeros(32000, dtype=np.float32)  # 2 seconds at 16 kHz
    segments, info = transcribe(Model(), audio, "en", progress=seen.append)
    assert info.language == "en" and len(segments) == 2
    assert seen[0] == 0.0 and seen[-1] == 1.0
    assert seen[1] == pytest.approx(0.4) and seen[2] == pytest.approx(0.8)


def _room(samples, delay, gain=0.7):
    """Return the samples as a room would hear them: delayed, quieter, and with two echoes."""
    heard = np.zeros(len(samples) + delay + 120, dtype=np.float32)
    heard[delay:delay + len(samples)] += gain * samples
    heard[delay + 40:delay + 40 + len(samples)] += 0.25 * gain * samples
    heard[delay + 90:delay + 90 + len(samples)] += 0.12 * gain * samples
    return heard


def _music(sample_count, sample_rate=16000):
    """Return a repeating tone sequence that stands in for music."""
    signal = np.zeros(sample_count, dtype=np.float32)
    frequencies = [220, 277, 330, 262, 196, 247, 294]
    step = sample_rate // 2
    # Place each half-second tone, and stop when the signal is full.
    for tone_index, frequency in enumerate(frequencies * 6):
        start = tone_index * step
        end = min(sample_count, start + step)
        if start >= sample_count:
            break
        times = np.arange(end - start) / sample_rate
        envelope = np.hanning(max(2, end - start))[:end - start]
        signal[start:end] += (0.4 * np.sin(2 * np.pi * frequency * times) + 0.2 * np.sin(2 * np.pi * 2 * frequency * times)) * envelope
    return signal


def _hvac(sample_count, seed, sample_rate=16000):
    """Return a steady hum and filtered noise that stand in for air handling."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, sample_count).astype(np.float32)
    noise = np.convolve(noise, np.ones(32, dtype=np.float32) / 32, mode="same").astype(np.float32)
    times = np.arange(sample_count) / sample_rate
    return (0.6 * noise + 0.4 * np.sin(2 * np.pi * 120 * times) + 0.2 * np.sin(2 * np.pi * 240 * times)).astype(np.float32)


def _speech_like(sample_count, sample_rate=16000):
    """Return a voiced tone with a little noise that stands in for speech."""
    rng = np.random.default_rng(4)
    times = np.arange(sample_count) / sample_rate
    voiced = (0.3 * np.sin(2 * np.pi * 140 * times) + 0.15 * np.sin(2 * np.pi * 280 * times)).astype(np.float32)
    voiced *= (0.55 + 0.45 * np.sin(2 * np.pi * 3 * times)).astype(np.float32)
    return voiced + 0.02 * rng.normal(0, 1, sample_count).astype(np.float32)


def test_music_reference_locks_and_a_missing_song_does_not():
    """A music reference locks to the delayed song and is left unused when the song is absent."""
    sample_rate = 16000
    speech = _speech_like(sample_rate * 4)
    song = _music(len(speech) + sample_rate)
    heard = _room(song, delay=int(0.35 * sample_rate))[:len(speech)]
    mix = (speech / np.std(speech) + heard / np.std(heard)).astype(np.float32)
    cancelled, info = cancel_reference(mix, song, kind="music")
    assert info["used"]
    assert abs(info["lag_seconds"] - 0.35) < 0.02
    assert np.std(cancelled) < np.std(mix)
    _same, missing = cancel_reference(speech, song, kind="music")
    assert not missing["used"]


def test_noise_reference_needs_the_same_hvac_run():
    """A noise reference locks to the same air-handling run and is left unused for a different run."""
    sample_rate = 16000
    speech = _speech_like(sample_rate * 4)
    air = _hvac(len(speech) + sample_rate, 1)
    heard = _room(air, delay=int(0.12 * sample_rate), gain=0.8)[:len(speech)]
    mix = (speech / np.std(speech) + heard / np.std(heard)).astype(np.float32)
    cancelled, info = cancel_reference(mix, air, kind="noise")
    assert info["used"]
    assert abs(info["lag_seconds"] - 0.12) < 0.02
    assert np.std(cancelled) < np.std(mix)
    _same, other = cancel_reference(mix, _hvac(len(air), 99), kind="noise")
    assert not other["used"]


def test_multilingual_lip_languages_and_word_groups():
    """Spanish, French, Arabic, and Chinese use the multilingual reader. Spanish pieces join into words."""
    assert reads("es") and reads("fr") and reads("ar") and reads("zh")
    assert not reads("en") and not reads("ru")
    tokens = ["<blank>", "▁mi", "▁nombre", "▁es"]
    grouped = _group_tokens(tokens, [1, 2, 3], "es")
    assert [word for word, _indexes in grouped] == ["mi", "nombre", "es"]
    chinese = _group_tokens(["<blank>", "大", "家"], [1, 2], "zh")
    assert [word for word, _indexes in chinese] == ["大", "家"]


def test_find_words_tags_whole_words_and_joined_characters():
    """A watch word matches a whole Combined word, a short phrase, or joined characters."""
    words = [
        {"word": "The", "start": 0.0, "end": 0.2, "confidence": 0.9},
        {"word": "fact,", "start": 0.2, "end": 0.5, "confidence": 0.8},
        {"word": "factor", "start": 0.5, "end": 0.9, "confidence": 0.7},
        {"word": "so", "start": 1.0, "end": 1.1, "confidence": 0.95},
        {"word": "much", "start": 1.1, "end": 1.4, "confidence": 0.6},
        {"word": "很", "start": 2.0, "end": 2.1, "confidence": 0.88},
        {"word": "多", "start": 2.1, "end": 2.3, "confidence": 0.77},
    ]
    matches = find_matches(words, ["fact", "so much", "很多", "FACT"])
    assert [match["query"] for match in matches] == ["fact", "so much", "很多"]
    assert matches[0]["text"] == "fact," and matches[0]["confidence"] == 80
    assert matches[1]["indexes"] == [3, 4] and matches[1]["confidence"] == 60
    assert matches[2]["indexes"] == [5, 6]
    assert all(match["text"] != "factor" for match in matches)


def test_chinese_lip_words_keep_their_characters():
    """Chinese lip words keep their characters, and each span ends before the next begins."""
    words = [
        {"word": "大家", "spike_start": 0.20, "spike_end": 0.28, "timed": True},
        {"word": "好", "spike_start": 0.40, "spike_end": 0.48, "timed": True},
    ]
    _span(words, 1.0)
    assert [word["word"] for word in words] == ["大家", "好"]
    assert words[0]["start"] < words[0]["end"] <= words[1]["start"]
