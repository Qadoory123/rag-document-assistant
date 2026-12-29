"""Retrieval indexes: hybrid lexical plus dense, fused with RRF.

Three signals rank the same chunks and reciprocal rank fusion (RRF)
combines the rankings with equal weights:

- TF-IDF cosine (scikit-learn), word 1-2 grams.
- BM25 over stemmed tokens, implemented here so there is no extra
  dependency and word forms match ("capitalists" finds "capitalist").
- Dense MiniLM embeddings through ONNX Runtime, using precomputed
  chunk embeddings shipped in ``data/embeddings.npz`` so the free
  hosting instance only encodes the question, never the corpus. The
  quantised model (about 23 MB, Apache 2.0) downloads on first use.
  Variants are tried in order of CPU support, widest first: AVX2
  quint8, then ARM64, AVX512 and AVX512-VNNI qint8, then fp32. The
  shipped chunk embeddings are built with the AVX2 variant, which is
  the one the deployed instance is expected to load. If every variant
  fails, retrieval falls back to the two lexical signals, keeps
  working, and logs why instead of failing silently.

Measured on the labelled sets in ``eval/``: the hybrid beats TF-IDF
alone on both the original and held-out questions. A cross-encoder
reranker was measured and rejected: it ranked worse than the fusion
and took seconds per query on a small CPU. Static Model2Vec embeddings
and LSA were also measured and ranked below MiniLM in the fusion.
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunker import Chunk
from .text import content_tokens

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.npz"
_MINILM_BASE = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
)
TOKENIZER_URL = f"{_MINILM_BASE}/tokenizer.json"
# Widest CPU support first. The AVX512-VNNI build needs a recent server
# CPU and fails to load on plainer hosting hardware, so it must not be
# the only option. fp32 is the last resort: about 90 MB and slower.
MODEL_VARIANTS = (
    ("quint8-avx2", f"{_MINILM_BASE}/onnx/model_quint8_avx2.onnx"),
    ("qint8-arm64", f"{_MINILM_BASE}/onnx/model_qint8_arm64.onnx"),
    ("qint8-avx512", f"{_MINILM_BASE}/onnx/model_qint8_avx512.onnx"),
    ("qint8-avx512-vnni", f"{_MINILM_BASE}/onnx/model_qint8_avx512_vnni.onnx"),
    ("fp32", f"{_MINILM_BASE}/onnx/model.onnx"),
)
RRF_K = 60
FUSION_DEPTH = 50


@dataclass
class SearchResult:
    chunk: Chunk
    # Fused RRF score normalised to roughly 0..1 (1 means every signal
    # ranked this chunk first). Ranking uses this score.
    score: float
    # Raw signal scores, kept for answerability features and display.
    tfidf_score: float = 0.0
    bm25_score: float = 0.0
    dense_score: float | None = None
    signals: dict = field(default_factory=dict)


def _top_indices(scores: np.ndarray, depth: int) -> list[int]:
    depth = min(depth, len(scores))
    ranked = np.argpartition(scores, -depth)[-depth:]
    ranked = ranked[np.argsort(scores[ranked])[::-1]]
    return [int(i) for i in ranked if scores[i] > 0]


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

    def scores(self, query: str) -> np.ndarray:
        query_vector = self._vectorizer.transform([query])
        return (self._matrix @ query_vector.T).toarray().ravel()

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        if k <= 0:
            return []
        scores = self.scores(query)
        return [
            SearchResult(
                chunk=self.chunks[i], score=float(scores[i]),
                tfidf_score=float(scores[i]),
            )
            for i in _top_indices(scores, k)
        ]


class Bm25Index:
    """BM25 over stemmed content tokens (k1=1.2, b=0.75)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("cannot build an index over zero chunks")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        doc_tokens = [content_tokens(c.text) for c in chunks]
        self.doc_lengths = np.array([len(d) for d in doc_tokens], dtype=float)
        self.average_length = float(self.doc_lengths.mean()) or 1.0
        document_frequency: Counter = Counter()
        for tokens in doc_tokens:
            document_frequency.update(set(tokens))
        total = len(chunks)
        self.idf = {
            term: math.log(1 + (total - n + 0.5) / (n + 0.5))
            for term, n in document_frequency.items()
        }
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, tokens in enumerate(doc_tokens):
            for term, count in Counter(tokens).items():
                self._postings[term].append((index, count))
        self.chunk_terms = [set(tokens) for tokens in doc_tokens]
        self.vocabulary = set(self.idf)

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        for term in content_tokens(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, count in self._postings[term]:
                length_norm = 1 - self.b + self.b * (
                    self.doc_lengths[index] / self.average_length
                )
                scores[index] += idf * count * (self.k1 + 1) / (
                    count + self.k1 * length_norm
                )
        return scores

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        if k <= 0:
            return []
        scores = self.scores(query)
        return [
            SearchResult(
                chunk=self.chunks[i], score=float(scores[i]),
                bm25_score=float(scores[i]),
            )
            for i in _top_indices(scores, k)
        ]


def _load_tokenizer(path: Path):
    """Load tokenizer.json on tokenizers 0.x and 1.x.

    Version 1.0 removed ``enable_truncation`` and direct encoding on
    the Tokenizer object: truncation is a ``Truncation`` object and
    ``compile()`` returns the encoder. Fresh installs get 1.x while
    older environments still have 0.x, so support both. Token ids are
    the same either way.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    if hasattr(tokenizer, "enable_truncation"):
        tokenizer.enable_truncation(max_length=256)
        return tokenizer
    from tokenizers import Truncation

    tokenizer.truncation = Truncation(max_length=256)
    return tokenizer.compile()


class OnnxMiniLm:
    """MiniLM sentence embeddings through ONNX Runtime.

    Chunk embeddings are precomputed and shipped with the repo; only
    the question is encoded live, which keeps the free hosting
    instance fast and inside its memory limit. Any failure (no
    network for the model download, missing embeddings, version
    mismatch) disables the dense signal instead of breaking search,
    and the reason is logged and kept on ``load_error``.
    """

    def __init__(
        self, chunks: list[Chunk], load_embeddings: bool = True
    ) -> None:
        self.chunks = chunks
        self.available = False
        # Which model variant loaded, and why dense is off when it is.
        # Surfaced in stats so a silent fallback is visible, not hidden.
        self.model_variant: str | None = None
        self.load_error: str | None = None
        self._embeddings: np.ndarray | None = None
        self._session = None
        self._tokenizer = None
        try:
            self._load(load_embeddings=load_embeddings)
            self.available = load_embeddings
        except Exception as error:
            self.available = False
            self.load_error = f"{type(error).__name__}: {error}"
            logger.warning(
                "dense retrieval disabled, lexical signals only: %s",
                self.load_error,
            )

    def _load(self, load_embeddings: bool = True) -> None:
        import onnxruntime as ort

        if load_embeddings:
            data = np.load(EMBEDDINGS_PATH)
            stored_ids = [str(x) for x in data["chunk_ids"]]
            if stored_ids != [c.chunk_id for c in self.chunks]:
                raise ValueError(
                    "precomputed embeddings do not match the corpus"
                )
            self._embeddings = data["embeddings"].astype(np.float64)
        cache_dir = self._cache_dir()
        tokenizer_path = self._download(TOKENIZER_URL, cache_dir / "tokenizer.json")
        self._tokenizer = _load_tokenizer(tokenizer_path)
        failures = []
        for variant, url in MODEL_VARIANTS:
            try:
                model_path = self._download(
                    url, cache_dir / f"model-{variant}.onnx"
                )
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                # A session can be created yet fail on first run when
                # the CPU lacks the instruction set the quantised
                # kernels need, so prove it encodes before accepting.
                self._session = session
                probe = self.encode(["dense retrieval probe"])
                if probe.shape[1] != 384:
                    raise ValueError(f"unexpected embedding shape {probe.shape}")
            except Exception as error:
                failures.append(f"{variant}: {type(error).__name__}: {error}")
                logger.warning(
                    "MiniLM variant %s failed to load: %s", variant, error
                )
                self._session = None
                continue
            self.model_variant = variant
            logger.info("dense retrieval using MiniLM variant %s", variant)
            return
        raise RuntimeError(
            "no MiniLM variant loaded (" + "; ".join(failures) + ")"
        )

    @staticmethod
    def _cache_dir() -> Path:
        configured = os.environ.get("RAG_MODEL_CACHE")
        candidates = []
        if configured:
            candidates.append(Path(configured))
        candidates.append(Path.home() / ".cache" / "rag-assistant")
        candidates.append(Path(tempfile.gettempdir()) / "rag-assistant")
        for candidate in candidates:
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                probe = candidate / ".write-probe"
                probe.write_bytes(b"ok")
                probe.unlink()
                return candidate
            except OSError as error:
                logger.warning(
                    "model cache %s not writable: %s", candidate, error
                )
        raise OSError("no writable model cache directory")

    @staticmethod
    def _download(url: str, target: Path) -> Path:
        if target.exists() and target.stat().st_size > 100_000:
            return target
        temporary = target.with_suffix(".part")
        request = urllib.request.Request(
            url, headers={"User-Agent": "rag-document-assistant/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:  # nosec B310 - hardcoded https URL
            temporary.write_bytes(response.read())
        if temporary.stat().st_size <= 100_000:
            temporary.unlink(missing_ok=True)
            raise OSError(f"downloaded file too small: {url}")
        temporary.replace(target)
        return target

    def encode(self, texts: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        max_length = max(len(e.ids) for e in encodings)
        ids = np.zeros((len(encodings), max_length), dtype=np.int64)
        mask = np.zeros_like(ids)
        types = np.zeros_like(ids)
        for row, encoding in enumerate(encodings):
            ids[row, : len(encoding.ids)] = encoding.ids
            mask[row, : len(encoding.ids)] = encoding.attention_mask
            types[row, : len(encoding.type_ids)] = encoding.type_ids
        hidden = self._session.run(
            None,
            {"input_ids": ids, "attention_mask": mask, "token_type_ids": types},
        )[0]
        weights = mask[:, :, None].astype(np.float64)
        pooled = (hidden * weights).sum(axis=1) / np.maximum(
            weights.sum(axis=1), 1e-9
        )
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.maximum(norms, 1e-12)

    def scores(self, query: str) -> np.ndarray | None:
        if not self.available:
            return None
        try:
            query_vector = self.encode([query])[0]
        except Exception as error:
            self.available = False
            self.load_error = f"{type(error).__name__}: {error}"
            logger.warning("dense retrieval disabled at query time: %s", error)
            return None
        return self._embeddings @ query_vector


class HybridIndex:
    """TF-IDF plus stemmed BM25 plus MiniLM, fused with RRF."""

    def __init__(self, chunks: list[Chunk], use_dense: bool = True) -> None:
        self.chunks = chunks
        self.tfidf = TfidfIndex(chunks)
        self.bm25 = Bm25Index(chunks)
        self.dense = OnnxMiniLm(chunks) if use_dense else None
        self._signal_cache: dict[str, dict[str, np.ndarray]] = {}

    @property
    def vocabulary_size(self) -> int:
        return self.tfidf.vocabulary_size

    @property
    def dense_available(self) -> bool:
        return bool(self.dense and self.dense.available)

    @property
    def dense_model_variant(self) -> str | None:
        return self.dense.model_variant if self.dense else None

    @property
    def dense_load_error(self) -> str | None:
        return self.dense.load_error if self.dense else None

    def term_weights(self) -> dict[str, float]:
        return self.tfidf.term_weights()

    def signal_scores(self, query: str) -> dict[str, np.ndarray]:
        # One question is scored several times (search, answerability,
        # agent follow-up); cache the last few so the dense encoder
        # runs once per question.
        cached = self._signal_cache.get(query)
        if cached is not None:
            return cached
        signals = {
            "tfidf": self.tfidf.scores(query),
            "bm25": self.bm25.scores(query),
        }
        if self.dense is not None:
            dense = self.dense.scores(query)
            if dense is not None:
                signals["dense"] = dense
        if len(self._signal_cache) >= 8:
            self._signal_cache.clear()
        self._signal_cache[query] = signals
        return signals

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        if k <= 0 or not query.strip():
            return []
        signals = self.signal_scores(query)
        fused: dict[int, float] = defaultdict(float)
        for scores in signals.values():
            for rank, index in enumerate(_top_indices(scores, FUSION_DEPTH), 1):
                fused[index] += 1.0 / (RRF_K + rank)
        # Normalise so 1.0 means every signal ranked the chunk first.
        scale = (RRF_K + 1) / len(signals)
        ranked = self._diversify(
            sorted(fused.items(), key=lambda item: -item[1]), k, scale
        )
        results = []
        for index, fused_score in ranked:
            results.append(
                SearchResult(
                    chunk=self.chunks[index],
                    score=round(fused_score * scale, 4),
                    tfidf_score=float(signals["tfidf"][index]),
                    bm25_score=float(signals["bm25"][index]),
                    dense_score=(
                        float(signals["dense"][index])
                        if "dense" in signals
                        else None
                    ),
                    signals={
                        name: float(values[index])
                        for name, values in signals.items()
                    },
                )
            )
        return results

    def _diversify(
        self, ranked: list[tuple[int, float]], k: int, scale: float
    ) -> list[tuple[int, float]]:
        """Greedy chapter diversification over the fused ranking.

        Neighbouring chunks from one chapter often crowd out the
        chapter that actually answers the question. Each already
        picked chunk from a chapter subtracts a small penalty from
        the next candidate from that chapter, so the top results
        cover more of the book. Measured on both labelled sets: this
        raised Hit@5 and MRR on each.
        """
        penalty = 0.1 / scale
        picked: list[tuple[int, float]] = []
        chapter_counts: dict[tuple[str, str], int] = {}
        pool = list(ranked)
        while pool and len(picked) < k:
            def adjusted(item: tuple[int, float]) -> float:
                chunk = self.chunks[item[0]]
                key = (chunk.book_title, chunk.chapter_label)
                return item[1] - penalty * chapter_counts.get(key, 0)

            best = max(pool, key=adjusted)
            pool.remove(best)
            picked.append(best)
            chunk = self.chunks[best[0]]
            key = (chunk.book_title, chunk.chapter_label)
            chapter_counts[key] = chapter_counts.get(key, 0) + 1
        return picked


class DenseIndex:
    """Optional sentence-transformers index, kept for local comparison.

    The deployed path uses OnnxMiniLm instead: PyTorch does not fit
    the free hosting memory limit.
    """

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
        return [
            SearchResult(
                chunk=self.chunks[i], score=float(scores[i]),
                dense_score=float(scores[i]),
            )
            for i in _top_indices(np.asarray(scores), k)
        ]
