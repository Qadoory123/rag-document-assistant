"""Glue: corpus -> chunks -> index -> cited answer."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .answer import Answer, ExtractiveGenerator, Generator
from .answerability import Answerability, assess
from .chunker import Chunk, chunk_corpus
from .index import HybridIndex, SearchResult
from .loader import Chapter, load_corpus

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


@dataclass
class AskResult:
    question: str
    answer: Answer
    sources: list[SearchResult]
    latency_ms: float


class RagEngine:
    def __init__(
        self,
        chunks: list[Chunk],
        generator: Generator | None = None,
        use_dense: bool = True,
    ) -> None:
        self.chunks = chunks
        self.index = HybridIndex(chunks, use_dense=use_dense)
        self.generator: Generator = generator or ExtractiveGenerator(
            term_weights=self.index.term_weights()
        )

    @classmethod
    def from_data_dir(
        cls,
        data_dir: Path = DEFAULT_DATA_DIR,
        download: bool = True,
        use_dense: bool = True,
    ) -> RagEngine:
        chapters = load_corpus(data_dir, download=download)
        return cls(chunk_corpus(chapters), use_dense=use_dense)

    @classmethod
    def from_chapters(cls, chapters: list[Chapter]) -> RagEngine:
        return cls(chunk_corpus(chapters))

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        return self.index.search(query, k=k)

    def answerability(
        self, question: str, sources: list[SearchResult]
    ) -> Answerability:
        return assess(question, self.index, sources)

    def ask(self, question: str, k: int = 5) -> AskResult:
        started = time.perf_counter()
        sources = self.search(question, k=k)
        verdict = self.answerability(question, sources)
        answer = self.generator.generate(
            question, sources, should_answer=verdict.should_answer
        )
        answer.answerability = verdict.probability
        latency_ms = (time.perf_counter() - started) * 1000
        return AskResult(
            question=question,
            answer=answer,
            sources=sources,
            latency_ms=latency_ms,
        )

    def stats(self) -> dict:
        per_book = Counter(chunk.book_title for chunk in self.chunks)
        chapters = {(c.book_title, c.chapter_label) for c in self.chunks}
        return {
            "books": len(per_book),
            "chapters": len(chapters),
            "chunks": len(self.chunks),
            "chunks_per_book": dict(per_book),
            "vocabulary_size": self.index.vocabulary_size,
            "dense_retrieval": self.index.dense_available,
            "dense_model_variant": self.index.dense_model_variant,
            "dense_load_error": self.index.dense_load_error,
            "total_words": sum(len(c.text.split()) for c in self.chunks),
        }
