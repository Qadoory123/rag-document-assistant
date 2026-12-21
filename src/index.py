"""Retrieval indexes.

Default: TF-IDF (scikit-learn), word 1-2 grams, English stop words
removed, sublinear term frequency, cosine similarity. No model download
and no API key.

Optional: dense embeddings with sentence-transformers
(all-MiniLM-L6-v2). It is only used if that package is installed; see
``requirements-optional.txt``. Nothing in the default path imports it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunker import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class TfidfIndex:
    """In-memory TF-IDF index over chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot build an index over zero chunks")
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = chunks
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            lowercase=True,
        )
        # Rows are L2-normalised by default, so a dot product with a
        # normalised query vector is cosine similarity.
        self._matrix = self._vectorizer.fit_transform([c.text for c in chunks])

    @property
    def vocabulary_size(self) -> int:
        return len(self._vectorizer.vocabulary_)

    def term_weights(self) -> dict[str, float]:
        """IDF weight per unigram, for scoring answer sentences."""
        return {
            term: float(self._vectorizer.idf_[index])
            for term, index in self._vectorizer.vocabulary_.items()
            if " " not in term
        }

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        if k <= 0:
            return []
        query_vector = self._vectorizer.transform([query])
        scores = (self._matrix @ query_vector.T).toarray().ravel()
        ranked = scores.argsort()[::-1][:k]
        return [
            SearchResult(chunk=self.chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]


class DenseIndex:
    """Optional MiniLM dense index. Requires sentence-transformers."""

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, chunks: list[Chunk]) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                "Dense retrieval is optional and needs sentence-transformers. "
                "Install it with: pip install -r requirements-optional.txt"
            ) from error
        if not chunks:
            raise ValueError("cannot build an index over zero chunks")
        self.chunks = chunks
        self._model = SentenceTransformer(self.MODEL_NAME)
        self._embeddings = self._model.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        if k <= 0:
            return []
        query_embedding = self._model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        scores = self._embeddings @ query_embedding
        ranked = scores.argsort()[::-1][:k]
        return [
            SearchResult(chunk=self.chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]
