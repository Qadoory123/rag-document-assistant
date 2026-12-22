"""Extractive answer composition with citations.

The default generator picks the sentences from the retrieved chunks that
best match the question, stitches them into a short answer, and attaches
a citation to each one. If retrieval is too weak it abstains instead of
guessing. The ``Generator`` protocol is the hook where a local LLM could
be plugged in later; nothing here needs a key or a network call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .index import SearchResult

# Below this cosine score the best chunk is treated as no evidence.
# Measured in eval/results.json: in-corpus and out-of-corpus scores overlap
# too much for a higher threshold to help without refusing real questions,
# so this stays low. See the evaluation section of the README.
DEFAULT_MIN_SCORE = 0.05
MAX_SENTENCES = 3

_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "who", "whom",
    "when", "where", "why", "how", "did", "does", "do", "in", "on", "at",
    "of", "to", "for", "and", "or", "with", "by", "from", "that", "this",
    "it", "its", "he", "she", "they", "his", "her", "their", "as", "be",
    "been", "had", "has", "have", "after", "before", "about", "into",
}
_TOKEN_RE = re.compile(r"[a-z0-9']+")
# Split on sentence-ending punctuation, but not after common abbreviations.
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bMr\.)(?<!\bMrs\.)(?<!\bDr\.)(?<!\bSt\.)(?<![A-Z]\.)"
    r"(?<=[.!?])\s+(?=[\"'“A-Z])"
)


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    abstained: bool = False
    best_score: float = 0.0


class Generator(Protocol):
    def generate(self, question: str, results: list[SearchResult]) -> Answer:
        ...


def content_words(text: str) -> set[str]:
    return {
        token.strip("'")
        for token in _TOKEN_RE.findall(text.lower())
        if token.strip("'") not in _STOP_WORDS and len(token) > 2
    }


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


class ExtractiveGenerator:
    """Default generator: best matching sentences, each cited."""

    def __init__(
        self,
        min_score: float = DEFAULT_MIN_SCORE,
        max_sentences: int = MAX_SENTENCES,
        term_weights: dict[str, float] | None = None,
    ) -> None:
        self.min_score = min_score
        self.max_sentences = max_sentences
        # IDF weights from the index, so a rare query word ("mad",
        # "Morlocks") counts for more than a common one ("Alice").
        # Without weights every matched word counts as 1.
        self.term_weights = term_weights or {}

    def generate(self, question: str, results: list[SearchResult]) -> Answer:
        best_score = results[0].score if results else 0.0
        if not results or best_score < self.min_score:
            return Answer(
                text=(
                    "I do not know. Nothing in the three books matches "
                    "that question closely enough to answer from."
                ),
                abstained=True,
                best_score=best_score,
            )

        query_words = content_words(question)
        scored: list[tuple[float, int, str, SearchResult]] = []
        seen: set[str] = set()
        for rank, result in enumerate(results):
            for sentence in split_sentences(result.chunk.text):
                key = sentence.lower()
                if key in seen or len(sentence.split()) < 5:
                    continue
                seen.add(key)
                matched = query_words & content_words(sentence)
                if not matched:
                    continue
                # Prefer sentences matching rarer query words, from
                # higher-ranked chunks. Chunk score breaks ties.
                overlap = sum(self.term_weights.get(word, 1.0) for word in matched)
                score = overlap + result.score - rank * 0.01
                scored.append((score, rank, sentence, result))

        if not scored:
            return Answer(
                text=(
                    "I do not know. The closest passages do not contain "
                    "a sentence that answers that question."
                ),
                abstained=True,
                best_score=best_score,
            )

        # Drop weak matches: keep only sentences whose query-word overlap
        # is at least half the best sentence's overlap. This stops a
        # sentence mentioning one common query word padding the answer.
        best_overlap = max(item[0] for item in scored)
        scored = [item for item in scored if item[0] >= best_overlap / 2]
        scored.sort(key=lambda item: item[0], reverse=True)
        # At most two sentences from any one chunk, so the answer is
        # not just a single passage repeated back.
        picked = []
        per_chunk: dict[str, int] = {}
        for item in scored:
            chunk_id = item[3].chunk.chunk_id
            if per_chunk.get(chunk_id, 0) >= 2:
                continue
            per_chunk[chunk_id] = per_chunk.get(chunk_id, 0) + 1
            picked.append(item)
            if len(picked) >= self.max_sentences:
                break
        # Present in retrieval order so the answer reads top-down.
        picked.sort(key=lambda item: item[1])

        lines = []
        citations: list[str] = []
        for _, _, sentence, result in picked:
            citation = result.chunk.citation
            lines.append(f"{sentence} ({citation})")
            if citation not in citations:
                citations.append(citation)
        return Answer(
            text=" ".join(lines),
            citations=citations,
            abstained=False,
            best_score=best_score,
        )
