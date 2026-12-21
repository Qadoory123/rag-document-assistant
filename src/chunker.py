"""Sliding-window chunking: 180 words per chunk, 40 words of overlap.

Window ends snap to a sentence boundary when one is nearby, so chunks
rarely cut a sentence in half. Every chunk keeps its book, chapter and
character offsets so citations can point back to the source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Chapter

DEFAULT_CHUNK_WORDS = 180
DEFAULT_OVERLAP_WORDS = 40
_SNAP_WINDOW = 30  # words either side of the target end to look for a full stop
_WORD_RE = re.compile(r"\S+")
_SENTENCE_END_RE = re.compile(r"[.!?][\"'”’)]?$")


@dataclass
class Chunk:
    chunk_id: str  # e.g. "frankenstein:chapter-5:003"
    book_title: str
    author: str
    chapter_label: str
    chapter_title: str
    index_in_chapter: int
    text: str
    char_start: int  # offsets within the chapter text
    char_end: int

    @property
    def citation(self) -> str:
        chapter = self.chapter_label
        if self.chapter_title:
            chapter = f"{chapter}, {self.chapter_title}"
        return f"{self.book_title}, {chapter} [{self.chunk_id}]"


def _snap_end(words: list[str], target_end: int) -> int:
    """Move a window end to the nearest sentence boundary, if close."""
    if target_end >= len(words):
        return len(words)
    for distance in range(_SNAP_WINDOW + 1):
        forward = target_end + distance
        if forward < len(words) and _SENTENCE_END_RE.search(words[forward - 1]):
            return forward
        backward = target_end - distance
        if backward > 0 and _SENTENCE_END_RE.search(words[backward - 1]):
            return backward
    return target_end


def chunk_chapter(
    chapter: Chapter,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    if chunk_words <= 0 or not 0 <= overlap_words < chunk_words:
        raise ValueError("need 0 <= overlap_words < chunk_words")
    matches = list(_WORD_RE.finditer(chapter.text))
    words = [match.group() for match in matches]
    if not words:
        return []

    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        end = _snap_end(words, min(start + chunk_words, len(words)))
        if end <= start:  # defensive: always make progress
            end = min(start + chunk_words, len(words))
        index = len(chunks)
        chapter_slug = re.sub(r"[^a-z0-9]+", "-", chapter.label.lower()).strip("-")
        chunks.append(
            Chunk(
                chunk_id=f"{chapter.book.slug}:{chapter_slug}:{index:03d}",
                book_title=chapter.book.title,
                author=chapter.book.author,
                chapter_label=chapter.label,
                chapter_title=chapter.title,
                index_in_chapter=index,
                text=" ".join(words[start:end]),
                char_start=matches[start].start(),
                char_end=matches[end - 1].end(),
            )
        )
        if end >= len(words):
            break
        start = max(end - overlap_words, start + 1)
    return chunks


def chunk_corpus(
    chapters: list[Chapter],
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for chapter in chapters:
        chunks.extend(chunk_chapter(chapter, chunk_words, overlap_words))
    return chunks
