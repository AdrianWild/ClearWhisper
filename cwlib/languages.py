"""Spoken languages the review window and the command line can ask for.

English and the other original packs stay on the Whisper small model already
in the program. Korean and Japanese use that same model with the language set.
The other languages added here use a separate model, downloaded the first time
that language is chosen. A language with no public continuous recognizer is
listed in docs/SUPPORTED_LANGUAGES.md and is not offered in the menu.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    group: str
    backend: str  # whisper, whisper-ft, wav2vec, mms, meitei
    whisper_lang: str | None = None
    repo: str | None = None
    mms_lang: str | None = None
    note: str = ""


# backend whisper: the shipped Whisper small model, language forced.
# backend whisper-ft: a Whisper fine-tune, converted for faster-whisper on first use.
# backend wav2vec: a Wav2Vec2 CTC model.
# backend mms: one adapter of facebook/mms-1b-all.
# backend meitei: MeiteiLon STT, which writes Meitei Mayek.
LANGUAGES: dict[str, Language] = {}


def _add(lang: Language) -> None:
    LANGUAGES[lang.code] = lang


for _lang in (
    Language("en", "English", "Already in ClearWhisper", "whisper", "en"),
    Language("es", "Spanish", "Already in ClearWhisper", "whisper", "es"),
    Language("ru", "Russian", "Already in ClearWhisper", "whisper", "ru"),
    Language("zh", "Chinese", "Already in ClearWhisper", "whisper", "zh"),
    Language("fr", "French", "Already in ClearWhisper", "whisper", "fr"),
    Language("ar", "Arabic", "Already in ClearWhisper", "whisper", "ar"),
    Language("hi", "Hindi", "Already in ClearWhisper", "whisper", "hi"),
    Language("ko", "South Korean", "Korean and Japanese", "whisper", "ko"),
    Language(
        "kp", "North Korean", "Korean and Japanese", "whisper", "ko",
        note="No public North Korean speech model was found. This transcript uses the Korean recognizer.",
    ),
    Language("ja", "Japanese", "Korean and Japanese", "whisper", "ja"),
    Language(
        "mni", "Manipuri", "Manipuri", "meitei",
        repo="Chingkheinganba/meiteilon-stt",
        note="Manipuri uses the MeiteiLon speech model and writes Meitei Mayek. The first run downloads it.",
    ),
    Language(
        "bo", "Tibetan, Lhasa", "Tibetan", "whisper-ft", "bo",
        repo="billingsmoore/tibetan-asr-nict-tib1-whisper-small",
        note="Lhasa Tibetan uses the Whisper small model from the 2026 Tibetan evaluation. The first run downloads it.",
    ),
    Language(
        "adx", "Tibetan, Amdo", "Tibetan", "whisper-ft", "bo",
        repo="billingsmoore/tibetan-asr-tibmd-amdo-whisper-small",
        note="Amdo Tibetan uses the dialect Whisper model from the 2026 Tibetan evaluation. The first run downloads it.",
    ),
    Language(
        "khg", "Tibetan, Kham", "Tibetan", "whisper-ft", "bo",
        repo="billingsmoore/tibetan-asr-tibmd-kham-whisper-small",
        note="Kham Tibetan uses the dialect Whisper model from the 2026 Tibetan evaluation. That checkpoint's own test score is weak. The first run downloads it.",
    ),
    Language(
        "sgs", "Tibetan, Shigatse", "Tibetan", "whisper-ft", "bo",
        repo="billingsmoore/tibetan-asr-tibmd-utsang-shigatse-whisper-small",
        note="Shigatse Tibetan uses the dialect Whisper model from the 2026 Tibetan evaluation. The first run downloads it.",
    ),
    Language(
        "bft", "Balti", "Near Tibet", "whisper-ft", "ur",
        repo="mohdali1/whisper-small-balti",
        note="Balti uses the BaltiVoice Whisper model. The first run downloads it.",
    ),
    Language(
        "dzo", "Dzongkha", "Near Tibet", "mms", mms_lang="dzo",
        note="Dzongkha uses the MMS speech model. The first run downloads it.",
    ),
    Language(
        "lbj", "Ladakhi", "Near Tibet", "mms", mms_lang="lbj",
        note="Ladakhi uses the MMS speech model. The first run downloads it.",
    ),
    Language(
        "xsr", "Sherpa", "Near Tibet", "mms", mms_lang="xsr",
        note="Sherpa uses the MMS speech model. The first run downloads it.",
    ),
    Language(
        "mn", "Mongolian, Khalkha", "Mongolian", "whisper-ft", "mn",
        repo="Blgn94/whisper-small-mn-v2",
        note="Khalkha Mongolian uses a Whisper small fine-tune. The first run downloads it.",
    ),
    Language(
        "mvf", "Mongolian, Chakhar", "Mongolian", "mms", mms_lang="mon",
        note="No separate Chakhar recognizer with a public checkpoint was usable here. This transcript uses the MMS Mongolian model, which writes Cyrillic.",
    ),
    Language(
        "bxr", "Buryat", "Mongolian", "wav2vec",
        repo="kibaraki/wav2vec2-large-xlsr-53-shinekhen-buryat",
        note="Buryat uses a Wav2Vec2 model trained on Shineken Buryat. It writes the phonetic spelling from that training set. The first run downloads it.",
    ),
    Language(
        "xal", "Kalmyk", "Mongolian", "wav2vec",
        repo="tugstugi/wav2vec2-large-xlsr-53-kalmyk",
        note="Kalmyk uses a Wav2Vec2 model. Its published score is about half the words wrong. The first run downloads it.",
    ),
):
    _add(_lang)


# Named by the user, and left out of the menu because no continuous recognizer could be run.
UNAVAILABLE = {
    "Bishnupriya Manipuri": "The only speech paper found recognizes 28 isolated words. There is no continuous speech-to-text model.",
    "Zangskari": "The speech work found builds tools from a documentary corpus. No public recognizer was available to run.",
}


def get(code: str | None) -> Language | None:
    """The language record for a menu code, or None when the code is empty or unknown."""
    if not code:
        return None
    return LANGUAGES.get(code)


def whisper_code(code: str | None) -> str | None:
    """Language token for the shipped Whisper model. None means detect."""
    lang = get(code)
    if lang is None:
        return code
    if lang.backend == "whisper":
        return lang.whisper_lang
    return code


def uses_shipped_whisper(code: str | None) -> bool:
    """True when this language is read by the Whisper model already in the program."""
    lang = get(code)
    return lang is None or lang.backend == "whisper"


def menu_groups() -> list[tuple[str, list[Language]]]:
    """Languages in menu order, grouped by the heading shown in the review window."""
    groups: list[tuple[str, list[Language]]] = []
    for lang in LANGUAGES.values():
        if not groups or groups[-1][0] != lang.group:
            groups.append((lang.group, []))
        groups[-1][1].append(lang)
    return groups
