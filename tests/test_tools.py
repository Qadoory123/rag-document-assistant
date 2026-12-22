import pytest

from src.tools import DocumentTools, safe_calculate
from test_engine import make_engine


def test_calculator_arithmetic_and_precedence():
    assert safe_calculate("2 + 3 * 4") == 14
    assert safe_calculate("(2 + 3) * 4") == 20
    assert safe_calculate("968 / 3 + sqrt(16)") == pytest.approx(326.6667, abs=0.001)
    assert safe_calculate("-5 + abs(-2)") == -3
    assert safe_calculate("2 ** 10") == 1024


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "x + 1",
        "[1, 2, 3][0]",
        "'a' * 3",
        "1 / 0",
        "10 ** 1000",
        "",
        "2 +",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_input(expression):
    with pytest.raises(ValueError):
        safe_calculate(expression)


def test_search_documents_tool():
    tools = DocumentTools(make_engine())
    results = tools.search_documents("Morlocks underground")
    assert results
    assert results[0].chunk.book_title == "The Time Machine"


def test_expand_context_returns_neighbours_in_same_chapter():
    engine = make_engine()
    tools = DocumentTools(engine)
    chunk_id = engine.chunks[0].chunk_id
    context = tools.expand_context(chunk_id, neighbours=1)
    assert context.chunks
    assert context.chunk_id == chunk_id
    assert all(
        chunk.chapter_label == engine.chunks[0].chapter_label
        for chunk in context.chunks
    )
    with pytest.raises(ValueError):
        tools.expand_context("nope:chapter-1:000")


def test_summarise_document_by_book_and_chapter():
    tools = DocumentTools(make_engine())
    summary = tools.summarise_document("frankenstein", chapter="chapter 5")
    assert summary.book_title == "Frankenstein"
    assert "creature" in summary.text.lower()
    assert summary.citations
    with pytest.raises(ValueError):
        tools.summarise_document("frankenstein", chapter="chapter 99")
    with pytest.raises(ValueError):
        tools.summarise_document("pride and prejudice")


def test_corpus_stats_tool():
    stats = DocumentTools(make_engine()).corpus_stats()
    assert stats["books"] == 3
    assert stats["chunks"] == 3
