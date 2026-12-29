"""Tests for the evaluation metrics (no network, tiny fake corpus)."""

from src.chunker import Chunk
from src.evaluate import first_relevant_rank, load_questions, summarise, threshold_sweep
from src.index import SearchResult


def chunk(book, label):
    return Chunk(
        chunk_id=f"{book}:{label}:000",
        book_title=book,
        author="Test",
        chapter_label=label,
        chapter_title="",
        index_in_chapter=0,
        text="some text",
        char_start=0,
        char_end=9,
    )


def test_first_relevant_rank():
    results = [
        SearchResult(chunk("Frankenstein", "Chapter 1"), 0.3),
        SearchResult(chunk("Frankenstein", "Chapter 5"), 0.2),
    ]
    assert first_relevant_rank(results, "Frankenstein", ["Chapter 5"]) == 2
    assert first_relevant_rank(results, "Frankenstein", ["Chapter 9"]) is None
    assert first_relevant_rank(results, "The Time Machine", ["Chapter 1"]) is None


def row(book, rank, best_score, abstained=False):
    return {
        "book": book,
        "rank": rank,
        "top1_book": book,
        "abstained": abstained,
        "citations": ["x"] if book else [],
        "term_recall": 0.5 if book else None,
        "latency_ms": 10.0,
        "best_score": best_score,
        "answerability": best_score,
    }


def test_summarise_metrics():
    rows = [
        row("Frankenstein", 1, 0.30),
        row("Frankenstein", 4, 0.10),
        row(None, None, 0.01, abstained=True),
    ]
    summary = summarise(rows)
    assert summary["hit_at_k"]["1"] == 0.5
    assert summary["hit_at_k"]["5"] == 1.0
    assert summary["mrr"] == 0.625
    assert summary["out_of_corpus_abstention_rate"] == 1.0
    assert summary["by_book"]["Frankenstein"]["questions"] == 2


def test_threshold_sweep_tradeoff():
    rows = [row("Frankenstein", 1, 0.20), row(None, None, 0.08, abstained=False)]
    sweep = {entry["threshold"]: entry for entry in threshold_sweep(rows)}
    assert sweep[0.05]["in_corpus_answered_rate"] == 1.0
    assert sweep[0.05]["out_of_corpus_abstention_rate"] == 0.0
    assert sweep[0.10]["out_of_corpus_abstention_rate"] == 1.0
    assert sweep[0.25]["in_corpus_answered_rate"] == 0.0


def test_labelled_question_set_is_well_formed():
    questions = load_questions()
    in_corpus = [q for q in questions if q["book"]]
    out_corpus = [q for q in questions if not q["book"]]
    assert len(in_corpus) == 30
    assert len(out_corpus) == 8
    assert len({q["id"] for q in questions}) == len(questions)
    for question in in_corpus:
        assert question["chapters"]
        assert question["expected_terms"]
