"""Find supplied words in the Combined transcript and tag each match.

The reviewer gives the words or short phrases to watch for. A match is a whole
word, or consecutive words, after case and edge punctuation are ignored. A query
with no spaces can also match consecutive words joined together, so a Chinese
phrase still matches when the recognizer wrote it as separate characters.
"""
from __future__ import annotations


def fold_word(text: str) -> str:
    """Return the letters and digits of a word, in case-folded form."""
    return "".join(character for character in text.casefold() if character.isalnum())


def clean_queries(queries: list[str]) -> list[str]:
    """Keep each non-empty query once, in the order it was given."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for query in queries:
        text = " ".join(str(query).split())
        key = text.casefold()
        if not text or not fold_word(text) or key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    return cleaned


def _percent(confidence: float) -> int:
    """Turn a 0–1 confidence into a whole percentage."""
    value = float(confidence)
    if value <= 1:
        value *= 100
    return int(round(value))


def find_matches(words: list[dict], queries: list[str]) -> list[dict]:
    """Return each Combined-word match, earliest first.

    Each match names the query, the transcript text, the start and end times,
    the lowest confidence in the match, and the word indexes it covers.
    """
    folded = [fold_word(word.get("word") or "") for word in words]
    matches: list[dict] = []
    for query in clean_queries(queries):
        parts = [fold_word(part) for part in query.split() if fold_word(part)]
        if not parts:
            continue
        width = len(parts)
        for index in range(0, len(words) - width + 1):
            if folded[index:index + width] == parts:
                matches.append(_match(words, query, index, width))
        # A query with no spaces can span several recognizer tokens.
        joined = "".join(parts)
        if width == 1 and len(joined) > 1:
            for start in range(len(words)):
                built = ""
                for end in range(start, len(words)):
                    built += folded[end]
                    if built == joined and end > start:
                        matches.append(_match(words, query, start, end - start + 1))
                        break
                    if len(built) >= len(joined):
                        break
    matches.sort(key=lambda item: (item["start"], item["end"], item["query"]))
    return matches


def _match(words: list[dict], query: str, index: int, width: int) -> dict:
    """Build one match record for a span of Combined words."""
    span = words[index:index + width]
    return {
        "query": query,
        "text": " ".join(word.get("word") or "" for word in span),
        "start": round(float(span[0]["start"]), 3),
        "end": round(float(span[-1]["end"]), 3),
        "confidence": min(_percent(word.get("confidence") or 0) for word in span),
        "indexes": list(range(index, index + width)),
    }
