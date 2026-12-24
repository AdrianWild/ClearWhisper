"""Translate a finished sound transcript into English.

The native words stay the transcript. English is a second line, written after
the sound words of the current stretch are kept and before faces and lips use
those words. Lip reading, voice matching, and confidence keep the spoken language.

The translator is NLLB-200 distilled. It reads the script each recognizer writes.
A language whose transcript does not match that translator is left untranslated,
and the assessment says why.
"""
from __future__ import annotations

import threading

MODEL = "facebook/nllb-200-distilled-600M"
TARGET = "eng_Latn"

# ClearWhisper language -> NLLB source code. The script has to match the transcript.
SOURCE = {
    "es": "spa_Latn",
    "ru": "rus_Cyrl",
    "zh": "zho_Hans",
    "fr": "fra_Latn",
    "ar": "arb_Arab",
    "hi": "hin_Deva",
    "ko": "kor_Hang",
    "kp": "kor_Hang",
    "ja": "jpn_Jpan",
    "bo": "bod_Tibt",
    "adx": "bod_Tibt",
    "khg": "bod_Tibt",
    "sgs": "bod_Tibt",
    "dzo": "dzo_Tibt",
    "mn": "khk_Cyrl",
    "mvf": "khk_Cyrl",
}

# Why a supported language is left in its own script.
NO_MATCH = {
    "mni": "Manipuri is written in Meitei Mayek. The translator reads Bengali-script Manipuri, so this transcript was not translated.",
    "bft": "No English translator matches the Balti transcript.",
    "lbj": "No English translator matches the Ladakhi transcript.",
    "xsr": "The Sherpa transcript is Devanagari, and no English translator matches that script.",
    "bxr": "The Buryat transcript is phonetic spelling. The translator reads Cyrillic Buryat, so this transcript was not translated.",
    "xal": "No English translator in this program matches the Kalmyk transcript.",
}

CAVEAT = {
    "zh": "Chinese is translated as Simplified Chinese.",
    "adx": "Amdo is translated with the Standard Tibetan translator.",
    "khg": "Kham is translated with the Standard Tibetan translator.",
    "sgs": "Shigatse is translated with the Standard Tibetan translator.",
    "mvf": "The Chakhar transcript is Cyrillic Mongolian, so the English uses the Mongolian translator.",
    "kp": "North Korean is translated with the Korean translator.",
}

_lock = threading.Lock()
_tokenizer = None
_model = None


def source_code(language: str | None) -> str | None:
    """NLLB source code when this language's transcript can be translated."""
    if not language or language == "en":
        return None
    return SOURCE.get(language)


def skip_note(language: str | None) -> str:
    """Why this language was not translated. Empty when translation can run, or the file is English."""
    if not language or language == "en" or language in SOURCE:
        return ""
    return NO_MATCH.get(language, "No English translator matches this language.")


def caveat(language: str | None) -> str:
    """A short note when translation runs, but the match is not exact."""
    return CAVEAT.get(language or "", "")


def phrases(words: list[dict]) -> list[dict]:
    """Group sound words the same way the review caption does: a pause, or 12 words."""
    groups: list[list[dict]] = []
    current: list[dict] = []
    for word in words:
        if current and (float(word["start"]) - float(current[-1]["end"]) > 0.8 or len(current) >= 12):
            groups.append(current)
            current = []
        current.append(word)
    if current:
        groups.append(current)
    out = []
    for group in groups:
        text = " ".join(str(word["word"]) for word in group).strip()
        if not text:
            continue
        out.append({
            "text": text,
            "start": float(group[0]["start"]),
            "end": float(group[-1]["end"]),
        })
    return out


def load():
    """Load the translator once. The first online run downloads it."""
    global _tokenizer, _model
    with _lock:
        if _model is not None:
            return _tokenizer, _model
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
        _model.eval()
        return _tokenizer, _model


class _TokenProgress:
    """Counts generated tokens. The first batch is the prompt, so it is skipped."""

    def __init__(self):
        self.tokens = 0
        self.prompt = True
        self.done = False
        self.ids = []

    def put(self, value):
        if self.prompt:
            self.prompt = False
            return
        if getattr(value, "shape", None) is not None and len(value.shape) > 1:
            value = value[0]
        added = value.tolist() if hasattr(value, "tolist") else list(value)
        self.ids.extend(added)
        self.tokens += len(added)

    def end(self):
        self.done = True


def translate_text(text: str, language: str, stopped=None, progress=None) -> str:
    """One phrase, from the spoken language into English.

    progress, if given, is called with a fraction that rises while the phrase
    is being written and stays below 1 until the phrase is finished.
    """
    import time

    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    source = source_code(language)
    if source is None:
        raise ValueError("this language has no matching English translator")
    tokenizer, model = load()
    tokenizer.src_lang = source
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    forced = tokenizer.convert_tokens_to_ids(TARGET)
    # The finished length is unknown. Start from the source length, then
    # stretch the estimate if the English line runs longer. The meter stays
    # under the phrase until the last token arrives.
    expected = max(8, int(encoded["input_ids"].shape[-1]))
    streamer = _TokenProgress()
    stop_now = {"stop": False}

    class _StopWhenAsked(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return stop_now["stop"]

    failure = []

    def run():
        try:
            with _lock, torch.no_grad():
                model.generate(
                    **encoded, forced_bos_token_id=forced, max_new_tokens=128, max_length=256,
                    streamer=streamer, stopping_criteria=StoppingCriteriaList([_StopWhenAsked()]))
        except Exception as e:  # noqa: BLE001
            failure.append(e)
            streamer.end()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        while not streamer.done:
            if stopped:
                stopped()
            if streamer.tokens >= expected * 0.9:
                expected = streamer.tokens + 4
            if progress:
                progress(min(0.95, streamer.tokens / expected))
            time.sleep(0.12)
    except BaseException:
        stop_now["stop"] = True
        while not streamer.done:
            time.sleep(0.05)
        worker.join()
        raise
    worker.join()
    if failure:
        raise failure[0]
    if progress:
        progress(1.0)
    return tokenizer.decode(streamer.ids, skip_special_tokens=True).strip()


def translate_words(words: list[dict], language: str | None, previous: list[dict] | None = None,
                    stopped=None, progress=None) -> list[dict]:
    """English lines for the sound transcript. A phrase already translated is reused.

    progress, if given, is called with a fraction from 0 to 1 after each phrase.
    """
    if source_code(language) is None or not words:
        return []
    known = {(round(item["start"], 3), item.get("source", "")): item for item in previous or []}
    lines = []
    groups = phrases(words)
    total = max(len(groups), 1)
    if progress:
        progress(0.0)
    for index, phrase in enumerate(groups):
        if stopped:
            stopped()
        key = (round(phrase["start"], 3), phrase["text"])
        old = known.get(key)
        if old and old.get("text"):
            lines.append(old)
        else:
            def phrase_progress(within, index=index, total=total):
                if progress:
                    progress((index + max(0.0, min(1.0, float(within)))) / total)

            english = translate_text(phrase["text"], language, stopped=stopped, progress=phrase_progress)
            lines.append({
                "text": english,
                "source": phrase["text"],
                "start": phrase["start"],
                "end": phrase["end"],
            })
        if progress:
            progress((index + 1) / total)
    return lines


def write_english(path, lines: list[dict]):
    """One English phrase per line, beside the native transcript."""
    path.write_text("".join(line["text"] + "\n" for line in lines if line.get("text")))
