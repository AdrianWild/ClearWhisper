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
    # English, and a file with no language, are left as they are.
    if not language or language == "en":
        return None
    return SOURCE.get(language)


def skip_note(language: str | None) -> str:
    """Why this language was not translated. Empty when translation can run, or the file is English."""
    # A language that can be translated, or English, needs no skip note.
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
    # Each word joins the current phrase, or starts a new one after a pause or 12 words.
    for word in words:
        if current and (float(word["start"]) - float(current[-1]["end"]) > 0.8 or len(current) >= 12):
            groups.append(current)
            current = []
        current.append(word)
    # The last phrase is kept when the transcript ends mid-phrase.
    if current:
        groups.append(current)
    phrases_out = []
    # Turn each group of words into one phrase.
    for group in groups:
        text = " ".join(str(word["word"]) for word in group).strip()
        # A phrase with no letters is skipped.
        if not text:
            continue
        phrases_out.append({
            "text": text,
            "start": float(group[0]["start"]),
            "end": float(group[-1]["end"]),
        })
    return phrases_out


def load():
    """Load the translator once. The first online run downloads it."""
    global _tokenizer, _model
    with _lock:
        # The translator is loaded once and reused.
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
        """Start with no generated tokens counted."""
        self.tokens = 0
        self.prompt = True
        self.done = False
        self.token_ids = []

    def put(self, value):
        # The first batch is the prompt, so it is not counted as generated text.
        """Count the newly generated tokens."""
        if self.prompt:
            self.prompt = False
            return
        # A batched tensor keeps only the first row.
        if getattr(value, "shape", None) is not None and len(value.shape) > 1:
            value = value[0]
        added = value.tolist() if hasattr(value, "tolist") else list(value)
        self.token_ids.extend(added)
        self.tokens += len(added)

    def end(self):
        """Mark the generated text as finished."""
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
    # A language with no matching translator cannot be translated.
    if source is None:
        raise ValueError("this language has no matching English translator")
    tokenizer, model = load()
    tokenizer.src_lang = source
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    forced_english = tokenizer.convert_tokens_to_ids(TARGET)
    # The finished length is unknown. Start from the source length, then
    # stretch the estimate if the English line runs longer. The meter stays
    # under the phrase until the last token arrives.
    expected = max(8, int(encoded["input_ids"].shape[-1]))
    streamer = _TokenProgress()
    stop_now = {"stop": False}

    class _StopWhenAsked(StoppingCriteria):
        """Stop generation when the review window asks the translation to stop."""
        def __call__(self, input_ids, scores, **kwargs):
            """Return whether the translation was asked to stop."""
            return stop_now["stop"]

    failure = []

    def run():
        """Generate the English phrase and keep any failure."""
        try:
            with _lock, torch.no_grad():
                model.generate(
                    **encoded, forced_bos_token_id=forced_english, max_new_tokens=128, max_length=256,
                    streamer=streamer, stopping_criteria=StoppingCriteriaList([_StopWhenAsked()]))
        except Exception as error:  # noqa: BLE001
            failure.append(error)
            streamer.end()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        # Wait until the phrase is finished, reporting progress as tokens arrive.
        while not streamer.done:
            if stopped:
                stopped()
            # Stretch the expected length when the English line is running long.
            if streamer.tokens >= expected * 0.9:
                expected = streamer.tokens + 4
            if progress:
                progress(min(0.95, streamer.tokens / expected))
            time.sleep(0.12)
    except BaseException:
        stop_now["stop"] = True
        # Wait for the generator to notice the stop before leaving.
        while not streamer.done:
            time.sleep(0.05)
        worker.join()
        raise
    worker.join()
    # A generator error is raised on the caller's thread.
    if failure:
        raise failure[0]
    if progress:
        progress(1.0)
    return tokenizer.decode(streamer.token_ids, skip_special_tokens=True).strip()


def translate_words(words: list[dict], language: str | None, previous: list[dict] | None = None,
                    stopped=None, progress=None) -> list[dict]:
    """English lines for the sound transcript. A phrase already translated is reused.

    progress, if given, is called with a fraction from 0 to 1 after each phrase.
    """
    # Nothing to translate when the language has no translator, or there are no words.
    if source_code(language) is None or not words:
        return []
    known = {(round(item["start"], 3), item.get("source", "")): item for item in previous or []}
    lines = []
    groups = phrases(words)
    phrase_count = max(len(groups), 1)
    if progress:
        progress(0.0)
    # Translate each phrase, reusing a previous English line when the source matches.
    for phrase_index, phrase in enumerate(groups):
        if stopped:
            stopped()
        key = (round(phrase["start"], 3), phrase["text"])
        previous_line = known.get(key)
        # A previous line with English text is reused.
        if previous_line and previous_line.get("text"):
            lines.append(previous_line)
        else:
            def phrase_progress(within, phrase_index=phrase_index, phrase_count=phrase_count):
                """Report progress across the phrases."""
                if progress:
                    progress((phrase_index + max(0.0, min(1.0, float(within)))) / phrase_count)

            english = translate_text(phrase["text"], language, stopped=stopped, progress=phrase_progress)
            lines.append({
                "text": english,
                "source": phrase["text"],
                "start": phrase["start"],
                "end": phrase["end"],
            })
        if progress:
            progress((phrase_index + 1) / phrase_count)
    return lines


def write_english(path, lines: list[dict]):
    """One English phrase per line, beside the native transcript."""
    path.write_text("".join(line["text"] + "\n" for line in lines if line.get("text")))
