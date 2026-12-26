"""Optional Whisper sizes, lip readers, and audio-visual readers."""
import pytest

from cwlib.weights import clean_weights, describe


def test_default_weights_stay_on_small_with_audio_visual_off():
    expected = {"whisper": "small", "lips": "auto_avsr", "av": False, "av_model": "off"}
    assert clean_weights({}) == expected
    assert clean_weights(None) == expected


def test_advanced_can_choose_the_larger_whisper_sizes_and_turn_audio_visual_on():
    assert clean_weights({"whisper": "large-v3", "av": True}) == {
        "whisper": "large-v3", "lips": "auto_avsr", "av": True, "av_model": "auto_avsr",
    }
    assert clean_weights({"whisper": "large-v3-turbo", "av": "off"}) == {
        "whisper": "large-v3-turbo", "lips": "auto_avsr", "av": False, "av_model": "off",
    }


def test_advanced_can_choose_a_lip_reader_and_an_audio_visual_reader():
    assert clean_weights({"lip_reader": "usr2_huge", "av_model": "avhubert"}) == {
        "whisper": "small", "lips": "usr2_huge", "av": True, "av_model": "avhubert",
    }
    assert describe("whisper", "large-v3") == "Poor room-microphone audio."
    assert describe("av", "avhubert") == "Heavy background babble."


def test_unknown_whisper_size_and_bad_audio_visual_flag_are_refused():
    with pytest.raises(ValueError, match="whisper"):
        clean_weights({"whisper": "huge"})
    with pytest.raises(ValueError, match="av"):
        clean_weights({"av": "maybe"})
    with pytest.raises(ValueError, match="lip reader"):
        clean_weights({"lip_reader": "flamingo"})
    with pytest.raises(ValueError, match="av_model"):
        clean_weights({"av_model": "whisper"})


def test_a_command_line_size_already_in_use_can_be_saved_again():
    assert clean_weights({"whisper": "medium"}, current="medium") == {
        "whisper": "medium", "lips": "auto_avsr", "av": False, "av_model": "off",
    }


def test_audio_visual_reader_is_unavailable_without_its_weights(tmp_path, monkeypatch):
    from cwlib import avsr

    monkeypatch.setattr(avsr, "CKPT", tmp_path / "missing.safetensors")
    assert avsr.available() is False


def test_usr2_and_avhubert_stay_unavailable_without_their_weights(tmp_path, monkeypatch):
    from cwlib import avhubert, usr2

    monkeypatch.setattr(usr2, "CKPT", tmp_path / "missing.pth")
    monkeypatch.setattr(avhubert, "CKPT", tmp_path / "missing.pt")
    assert usr2.available() is False
    assert avhubert.available() is False
    assert "not installed" in avhubert.missing_reason()
