"""Answerability check: should the system answer or abstain?

A single retrieval-score threshold cannot separate answerable from
out-of-corpus questions, because raw scores are not comparable across
questions. This module combines evidence features instead: retrieval
score shape, IDF-weighted query-term coverage in the top chunks,
out-of-vocabulary mass (terms the corpus has never seen), absent
capitalised entities, and normalised BM25 strength.

The logistic weights were trained offline on the original labelled
set in eval/questions.json and are stored here as constants with
their feature means and scales, so there is no training at runtime
and the rule stays inspectable. Performance is reported on the
separate held-out set in eval/heldout_questions.json, which was not
used for training. See the evaluation section of the README.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .index import HybridIndex, SearchResult
from .text import content_tokens

# Refuse below this answerability probability. Chosen on the training
# set to keep false refusals rare while refusing most out-of-corpus
# questions; the trade-off table is in eval/results.json.
REFUSE_BELOW = 0.35

FEATURES = (
    "cos1",
    "gap",
    "cov1",
    "cov3",
    "oov",
    "ent_frac",
    "bm25_norm",
    "bm25_gap",
    "agree",
    "avg_idf",
    "dense1",
)

# Trained on eval/questions.json (38 questions). Replaced by the
# training script output; see docs/design.md for provenance.
_MEANS = [0.1384, 0.0294, 0.5533, 0.7268, 0.0768, 0.3592, 0.7867, 0.1018, 0.5, 3.6818, 0.5245]
_SCALES = [0.0597, 0.0371, 0.2286, 0.2036, 0.1433, 0.363, 0.3232, 0.1052, 0.5, 0.8381, 0.1659]
_WEIGHTS = [0.611, 0.318, -0.278, -0.028, 0.046, 0.103, 0.151, 0.236, -0.19, -0.577, 1.59]
_INTERCEPT = 1.68

_CAPITALISED_RE = re.compile(
    r"(?<!^)(?<![.!?]\s)\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)\b"
)
_NUMBER_RE = re.compile(r"\d+")


@dataclass
class Answerability:
    probability: float
    features: dict

    @property
    def should_answer(self) -> bool:
        return self.probability >= REFUSE_BELOW


def extract_features(
    question: str, index: HybridIndex, results: list[SearchResult]
) -> dict:
    """Evidence features for one question against the hybrid index."""
    signals = index.signal_scores(question)
    tfidf = signals["tfidf"]
    bm25 = signals["bm25"]
    order = np.argsort(tfidf)[::-1]
    top1 = float(tfidf[order[0]]) if len(order) else 0.0
    top2 = float(tfidf[order[1]]) if len(order) > 1 else 0.0

    idf = index.bm25.idf
    max_idf = max(idf.values()) if idf else 1.0
    terms = list(dict.fromkeys(content_tokens(question)))
    weights = {term: idf.get(term, max_idf) for term in terms}
    total_weight = sum(weights.values()) or 1.0
    oov = (
        sum(w for term, w in weights.items() if term not in idf) / total_weight
    )

    # Coverage is measured on the fused top chunks the answer would use.
    positions = {chunk.chunk_id: i for i, chunk in enumerate(index.chunks)}
    result_positions = [positions[r.chunk.chunk_id] for r in results]

    def coverage(positions_to_use: list[int]) -> float:
        if not positions_to_use:
            return 0.0
        present: set[str] = set()
        for position in positions_to_use:
            present |= index.bm25.chunk_terms[position]
        return (
            sum(w for term, w in weights.items() if term in present)
            / total_weight
        )

    entities = [
        word.lower()
        for match in _CAPITALISED_RE.findall(question)
        for word in match.split()
    ]
    corpus_terms = index.bm25.vocabulary
    ent_frac = (
        sum(1 for word in entities if word not in corpus_terms) / len(entities)
        if entities
        else 0.0
    )
    bm25_order = np.argsort(bm25)[::-1]
    bm25_top1 = float(bm25[bm25_order[0]]) if len(bm25_order) else 0.0
    bm25_top2 = float(bm25[bm25_order[1]]) if len(bm25_order) > 1 else 0.0
    dense = signals.get("dense")
    return {
        "cos1": top1,
        "gap": top1 - top2,
        "cov1": coverage(result_positions[:1]),
        "cov3": coverage(result_positions[:3]),
        "oov": oov,
        "ent_frac": ent_frac,
        "bm25_norm": bm25_top1 / total_weight,
        "bm25_gap": (bm25_top1 - bm25_top2) / total_weight,
        "agree": float(
            bool(result_positions)
            and result_positions[0] == int(bm25_order[0])
        ),
        "avg_idf": total_weight / max(len(terms), 1),
        "dense1": float(dense.max()) if dense is not None else 0.0,
        "numbers_absent": sum(
            1
            for number in _NUMBER_RE.findall(question)
            if number not in corpus_terms
            and not any(number in c.text for c in index.chunks)
        ),
    }


def assess(
    question: str, index: HybridIndex, results: list[SearchResult]
) -> Answerability:
    features = extract_features(question, index, results)
    if not results or not content_tokens(question):
        return Answerability(0.0, features)
    if features["numbers_absent"] > 0:
        # A year or figure the corpus never mentions cannot be
        # answered from it, however topical the retrieved chunks look.
        return Answerability(0.05, features)
    logit = _INTERCEPT
    for name, mean, scale, weight in zip(
        FEATURES, _MEANS, _SCALES, _WEIGHTS, strict=True
    ):
        logit += weight * (features[name] - mean) / scale
    probability = 1.0 / (1.0 + math.exp(-logit))
    return Answerability(probability, features)
