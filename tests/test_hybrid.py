"""Hybrid retrieval, answerability, and LLM-layer tests.

These run on a tiny in-memory corpus with dense retrieval disabled, so
they need no model download and no network.
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from src.answer import Answer
from src.answerability import assess
from src.chunker import Chunk
from src.engine import RagEngine
from src.index import Bm25Index, HybridIndex
from src.llm import GroqAnswerer
from src.text import content_tokens, stem


def make_chunk(chunk_id: str, book: str, chapter: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        book_title=book,
        author="Test Author",
        chapter_label=chapter,
        chapter_title="",
        index_in_chapter=0,
        text=text,
        char_start=0,
        char_end=len(text),
    )


CHUNKS = [
    make_chunk(
        "alice:chapter-i:000",
        "Alice's Adventures in Wonderland",
        "Chapter I",
        "Alice saw the White Rabbit take a watch from its waistcoat "
        "pocket and hurried after it down the rabbit hole.",
    ),
    make_chunk(
        "frankenstein:chapter-17:000",
        "Frankenstein",
        "Chapter 17",
        "The creature demanded a female companion, a creature of "
        "another sex, but as hideous as himself.",
    ),
    make_chunk(
        "time:chapter-ix:000",
        "The Time Machine",
        "Chapter IX",
        "The Morlocks lived underground in vast machine halls and "
        "came up at night to hunt the Eloi.",
    ),
]


def test_stemmer_matches_word_forms():
    assert stem("capitalists") == stem("capitalist")
    assert stem("rescues") == stem("rescue")
    assert content_tokens("The Morlocks were underground") == [
        "morlock",
        "underground",
    ]


def test_bm25_finds_stemmed_match():
    index = Bm25Index(CHUNKS)
    results = index.search("Where do Morlocks live underground?", k=2)
    assert results[0].chunk.book_title == "The Time Machine"


def test_hybrid_ranks_relevant_chunk_first_without_dense():
    index = HybridIndex(CHUNKS, use_dense=False)
    results = index.search("What did the creature demand?", k=3)
    assert results[0].chunk.book_title == "Frankenstein"
    assert 0 < results[0].score <= 1.0
    assert results[0].dense_score is None


def test_answerability_refuses_absent_number():
    engine = RagEngine(CHUNKS, use_dense=False)
    asked = engine.ask("What was the stock market return in 2024?")
    assert asked.answer.abstained
    assert asked.answer.answerability < 0.35


def test_answerability_empty_question():
    engine = RagEngine(CHUNKS, use_dense=False)
    verdict = assess("", engine.index, [])
    assert verdict.probability == 0.0
    assert not verdict.should_answer


def _fallback() -> Answer:
    return Answer(
        text="Extractive answer. (Frankenstein, Chapter 17)",
        citations=["Frankenstein, Chapter 17"],
        abstained=False,
        best_score=0.9,
    )


def _results():
    engine = RagEngine(CHUNKS, use_dense=False)
    return engine.search("What did the creature demand?", k=2)


def test_llm_no_key_uses_fallback():
    outcome = GroqAnswerer().answer("q", _results(), _fallback(), None)
    assert not outcome.used_llm
    assert outcome.answer.text.startswith("Extractive")


def test_llm_valid_cited_reply_is_used_and_cached():
    calls = []

    def transport(payload, api_key):
        calls.append(api_key)
        return {
            "choices": [
                {
                    "message": {
                        "content": "He demanded a female companion [1]."
                    }
                }
            ]
        }

    answerer = GroqAnswerer(transport=transport)
    first = answerer.answer("q", _results(), _fallback(), "visitor-key")
    second = answerer.answer("q", _results(), _fallback(), "visitor-key")
    assert first.used_llm and second.used_llm
    assert first.answer.citations
    assert len(calls) == 1  # second answer came from cache


def test_llm_uncited_or_failed_reply_falls_back():
    def uncited(payload, api_key):
        return {"choices": [{"message": {"content": "No citations here."}}]}

    outcome = GroqAnswerer(transport=uncited).answer(
        "q", _results(), _fallback(), "visitor-key"
    )
    assert not outcome.used_llm

    def broken(payload, api_key):
        raise RuntimeError("network down")

    outcome = GroqAnswerer(transport=broken).answer(
        "q", _results(), _fallback(), "visitor-key"
    )
    assert not outcome.used_llm
    assert outcome.answer.text.startswith("Extractive")


def test_llm_never_overrides_abstention():
    abstained = Answer(text="I do not know.", abstained=True)
    outcome = GroqAnswerer(
        transport=lambda payload, key: {
            "choices": [{"message": {"content": "Made up [1]."}}]
        }
    ).answer("q", _results(), abstained, "visitor-key")
    assert not outcome.used_llm


@settings(max_examples=40, deadline=None)
@given(st.text(max_size=80))
def test_search_scores_bounded(query):
    index = HybridIndex(CHUNKS, use_dense=False)
    results = index.search(query, k=3)
    scores = [r.score for r in results]
    # Chapter diversification may reorder slightly, so scores are
    # bounded but not guaranteed sorted.
    assert all(0 < score <= 1.0 for score in scores)


@settings(max_examples=40, deadline=None)
@given(st.text(max_size=80))
def test_answerability_probability_bounded(query):
    engine = RagEngine(CHUNKS, use_dense=False)
    results = engine.search(query, k=3)
    verdict = assess(query, engine.index, results)
    assert 0.0 <= verdict.probability <= 1.0


def test_dense_load_failure_is_reported_not_silent():
    # Tiny corpus ids cannot match the shipped embeddings, so dense
    # must disable itself and say why instead of failing silently.
    index = HybridIndex(CHUNKS, use_dense=True)
    assert not index.dense_available
    assert index.dense_load_error is not None
    assert "embeddings" in index.dense_load_error
    # Lexical signals still answer.
    assert index.search("White Rabbit watch", k=1)


def test_model_variants_start_with_widest_cpu_support():
    from src.index import MODEL_VARIANTS

    names = [name for name, _url in MODEL_VARIANTS]
    assert names[0] == "quint8-avx2"
    assert names[-1] == "fp32"
    assert all(url.startswith("https://huggingface.co/") for _n, url in MODEL_VARIANTS)


def test_cache_dir_falls_back_when_home_unwritable(tmp_path, monkeypatch):
    from src import index as index_module

    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    monkeypatch.setenv("RAG_MODEL_CACHE", str(blocked / "cache"))
    monkeypatch.setattr(
        index_module.Path, "home", classmethod(lambda cls: blocked)
    )
    cache = index_module.OnnxMiniLm._cache_dir()
    assert cache.is_dir()
    assert str(blocked) not in str(cache)


def test_tokenizer_loader_supports_old_and_new_api(tmp_path, monkeypatch):
    # tokenizers 1.x removed enable_truncation and direct encoding;
    # 0.x has no compile(). Both shapes must yield an encoder.
    import sys
    import types

    from src.index import _load_tokenizer

    class Encoding:
        ids = [101, 102]
        type_ids = [0, 0]
        attention_mask = [1, 1]

    class OldTokenizer:
        @classmethod
        def from_file(cls, path):
            return cls()

        def enable_truncation(self, max_length):
            self.max_length = max_length

        def encode_batch(self, texts):
            return [Encoding() for _ in texts]

    class NewTokenizer:
        truncation = None

        @classmethod
        def from_file(cls, path):
            return cls()

        def compile(self):
            outer = self

            class Compiled:
                def encode_batch(self, texts):
                    assert outer.truncation.max_length == 256
                    return [Encoding() for _ in texts]

            return Compiled()

    class Truncation:
        def __init__(self, max_length):
            self.max_length = max_length

    for tokenizer_cls in (OldTokenizer, NewTokenizer):
        fake = types.ModuleType("tokenizers")
        fake.Tokenizer = tokenizer_cls
        fake.Truncation = Truncation
        monkeypatch.setitem(sys.modules, "tokenizers", fake)
        encoder = _load_tokenizer(tmp_path / "tokenizer.json")
        assert encoder.encode_batch(["hello"])[0].ids == [101, 102]
