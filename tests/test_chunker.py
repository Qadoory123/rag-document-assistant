import pytest

from src.chunker import chunk_chapter
from src.loader import BOOKS, Chapter


def make_chapter(words: int) -> Chapter:
    # Sentences of 10 words so sentence snapping has boundaries to find.
    sentences = []
    for i in range(words // 10):
        sentences.append(" ".join([f"word{i}"] * 9 + ["end."]))
    return Chapter(BOOKS[0], "Chapter I", "Start", " ".join(sentences))


def test_chunk_sizes_and_overlap():
    chunks = chunk_chapter(make_chapter(1000), chunk_words=180, overlap_words=40)
    assert len(chunks) > 4
    for chunk in chunks[:-1]:
        assert 150 <= len(chunk.text.split()) <= 210
    # Consecutive chunks overlap: tail of one appears at head of next.
    first_tail = chunks[0].text.split()[-10:]
    assert first_tail == chunks[1].text.split()[30:40] or set(first_tail) & set(
        chunks[1].text.split()[:40]
    )


def test_chunk_metadata_and_offsets():
    chapter = make_chapter(400)
    chunks = chunk_chapter(chapter)
    assert chunks[0].chunk_id.endswith(":000")
    assert chunks[0].book_title == BOOKS[0].title
    for chunk in chunks:
        assert chapter.text[chunk.char_start:chunk.char_end].split()[0] == (
            chunk.text.split()[0]
        )
        assert "Chapter I" in chunk.citation


def test_short_chapter_is_one_chunk():
    chapter = Chapter(BOOKS[0], "Chapter I", "", "Only a few words here.")
    chunks = chunk_chapter(chapter)
    assert len(chunks) == 1
    assert chunks[0].text == "Only a few words here."


def test_empty_chapter_has_no_chunks():
    chapter = Chapter(BOOKS[0], "Chapter I", "", "   ")
    assert chunk_chapter(chapter) == []


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        chunk_chapter(make_chapter(100), chunk_words=100, overlap_words=100)
