"""Shared tokenisation with a light suffix stemmer.

Literary questions rarely reuse the book's exact word forms
("capitalists" against "capitalist", "rescues" against "rescue"), so
lexical retrieval and coverage checks share one small stemmer. It is
deliberately crude and deterministic: no dictionary, no dependency,
and the same rules for documents and questions.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9']+")

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "who", "whom",
    "when", "where", "why", "how", "did", "does", "do", "in", "on", "at",
    "of", "to", "for", "and", "or", "with", "by", "from", "that", "this",
    "it", "its", "he", "she", "they", "his", "her", "their", "as", "be",
    "been", "had", "has", "have", "after", "before", "about", "into",
}


def stem(word: str) -> str:
    """Strip common English suffixes so word forms match each other."""
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("es"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def content_tokens(text: str) -> list[str]:
    """Stemmed content tokens, stop words and short tokens removed."""
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower()):
        word = raw.strip("'")
        if word and word not in STOP_WORDS and len(word) > 2:
            tokens.append(stem(word))
    return tokens


def content_word_set(text: str) -> set[str]:
    return set(content_tokens(text))
