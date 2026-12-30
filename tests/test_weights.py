"""Optional Whisper sizes, lip readers, and audio-visual readers."""
import pytest

from cwlib.weights import clean_weights, describe


def test_default_weights_stay_on_small_with_audio_visual_off():
    """An empty choice keeps the small speech model and leaves lips with sound off."""
    expected = {"whisper": "small", "lips": "auto_avsr", "av": False, "av_model": "off"}
    assert clean_weights({}) == expected
    assert clean_weights(None) == expected


def test_advanced_can_choose_the_larger_whisper_sizes_and_turn_audio_visual_on():
    """The larger speech models can be chosen, and audio-visual reading can be turned on or off."""
    assert clean_weights({"whisper": "large-v3", "av": True}) == {
        "whisper": "large-v3", "lips": "auto_avsr", "av": True, "av_model": "auto_avsr",
    }
    assert clean_weights({"whisper": "large-v3-turbo", "av": "off"}) == {
        "whisper": "large-v3-turbo", "lips": "auto_avsr", "av": False, "av_model": "off",
    }


def test_advanced_can_choose_a_lip_reader_and_an_audio_visual_reader():
    """A lip reader and an audio-visual reader can be chosen, and each choice has a job line."""
    assert clean_weights({"lip_reader": "usr2_huge", "av_model": "avhubert"}) == {
        "whisper": "small", "lips": "usr2_huge", "av": True, "av_model": "avhubert",
    }
    assert describe("whisper", "large-v3") == "Poor room-microphone audio."
    assert describe("av", "avhubert") == "Heavy background babble."


def test_unknown_whisper_size_and_bad_audio_visual_flag_are_refused():
    """An unknown speech size, lip reader, or audio-visual choice is refused."""
    with pytest.raises(ValueError, match="whisper"):
        clean_weights({"whisper": "huge"})
    with pytest.raises(ValueError, match="av"):
        clean_weights({"av": "maybe"})
    with pytest.raises(ValueError, match="lip reader"):
        clean_weights({"lip_reader": "flamingo"})
    with pytest.raises(ValueError, match="av_model"):
        clean_weights({"av_model": "whisper"})


def test_a_command_line_size_already_in_use_can_be_saved_again():
    """A speech size already in use can be saved again even when it is not in the menu."""
    assert clean_weights({"whisper": "medium"}, current="medium") == {
        "whisper": "medium", "lips": "auto_avsr", "av": False, "av_model": "off",
    }


def test_audio_visual_reader_is_unavailable_without_its_weights(tmp_path, monkeypatch):
    """The audio-visual reader reports itself unavailable when its weights file is missing."""
    from cwlib import avsr

    monkeypatch.setattr(avsr, "CKPT", tmp_path / "missing.safetensors")
    assert avsr.available() is False


def test_usr2_and_avhubert_stay_unavailable_without_their_weights(tmp_path, monkeypatch):
    """USR 2.0 and AV-HuBERT report themselves unavailable when their weights are missing."""
    from cwlib import avhubert, usr2

    monkeypatch.setattr(usr2, "CKPT", tmp_path / "missing.pth")
    monkeypatch.setattr(avhubert, "CKPT", tmp_path / "missing.pt")
    assert usr2.available() is False
    assert avhubert.available() is False
    assert "not installed" in avhubert.missing_reason()
