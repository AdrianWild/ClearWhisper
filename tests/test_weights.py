"""Optional Whisper sizes and the audio-visual switch."""
import pytest

from cwlib.weights import clean_weights


def test_default_weights_stay_on_small_with_audio_visual_off():
    assert clean_weights({}) == {"whisper": "small", "av": False}
    assert clean_weights(None) == {"whisper": "small", "av": False}


def test_advanced_can_choose_the_larger_whisper_sizes_and_turn_audio_visual_on():
    assert clean_weights({"whisper": "large-v3", "av": True}) == {"whisper": "large-v3", "av": True}
    assert clean_weights({"whisper": "large-v3-turbo", "av": "off"}) == {
        "whisper": "large-v3-turbo", "av": False,
    }


def test_unknown_whisper_size_and_bad_audio_visual_flag_are_refused():
    with pytest.raises(ValueError, match="whisper"):
        clean_weights({"whisper": "huge"})
    with pytest.raises(ValueError, match="av"):
        clean_weights({"av": "maybe"})


def test_a_command_line_size_already_in_use_can_be_saved_again():
    assert clean_weights({"whisper": "medium"}, current="medium") == {"whisper": "medium", "av": False}


def test_audio_visual_reader_is_unavailable_without_its_weights(tmp_path, monkeypatch):
    from cwlib import avsr

    monkeypatch.setattr(avsr, "CKPT", tmp_path / "missing.safetensors")
    assert avsr.available() is False
