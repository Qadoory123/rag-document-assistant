from src.answer import ExtractiveGenerator, split_sentences
from src.engine import RagEngine
from src.loader import BOOKS, Chapter


def make_engine() -> RagEngine:
    chapters = [
        Chapter(
            BOOKS[0],
            "Chapter I",
            "Down the Rabbit-Hole",
            "Alice saw a White Rabbit with pink eyes run close by her. "
            "The Rabbit took a watch out of its waistcoat pocket. "
            "Alice followed the Rabbit down the rabbit hole without thinking. "
            "She fell down a very deep well lined with cupboards and bookshelves.",
        ),
        Chapter(
            BOOKS[1],
            "Chapter IX",
            "The Morlocks",
            "The Morlocks were ape-like creatures who lived underground. "
            "They feared the light and came out only at night. "
            "The Eloi lived above ground in great halls and ate fruit.",
        ),
        Chapter(
            BOOKS[2],
            "Chapter 5",
            "",
            "Victor Frankenstein assembled his creature from dead body parts. "
            "On a dreary night of November he saw the creature open its dull yellow eye. "
            "He rushed out of the room in horror at what he had made.",
        ),
    ]
    return RagEngine.from_chapters(chapters)


def test_search_finds_the_right_book():
    engine = make_engine()
    results = engine.search("Who are the Morlocks who live underground?")
    assert results
    assert results[0].chunk.book_title == "The Time Machine"
    assert results[0].score > 0


def test_ask_answers_with_citation():
    engine = make_engine()
    result = engine.ask("Why did Alice follow the White Rabbit down the hole?")
    assert not result.answer.abstained
    assert "Rabbit" in result.answer.text
    assert result.answer.citations
    assert "Alice's Adventures in Wonderland" in result.answer.citations[0]
    assert result.latency_ms >= 0


def test_ask_abstains_on_out_of_corpus_question():
    engine = make_engine()
    result = engine.ask("What is the capital of France and its population?")
    assert result.answer.abstained
    assert "do not know" in result.answer.text


def test_stats_counts():
    engine = make_engine()
    stats = engine.stats()
    assert stats["books"] == 3
    assert stats["chapters"] == 3
    assert stats["chunks"] == 3
    assert stats["vocabulary_size"] > 0


def test_split_sentences_keeps_abbreviations():
    text = "Mr. Wells wrote a book. Dr. Frankenstein is not real. It rained."
    sentences = split_sentences(text)
    assert sentences[0] == "Mr. Wells wrote a book."
    assert len(sentences) == 3


def test_extractive_generator_abstains_without_results():
    answer = ExtractiveGenerator().generate("anything", [])
    assert answer.abstained
