"""Tools the agent loop can call.

Every tool is plain local Python. The calculator parses arithmetic with
the ``ast`` module and only allows numbers, a small set of operators and
a few maths functions, so a request can never run arbitrary code.
"""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .answer import content_words, split_sentences
from .chunker import Chunk
from .engine import RagEngine
from .index import SearchResult

MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 100

_BOOK_ALIASES = {
    "alice": "Alice's Adventures in Wonderland",
    "wonderland": "Alice's Adventures in Wonderland",
    "time machine": "The Time Machine",
    "frankenstein": "Frankenstein",
}


@dataclass
class SummaryResult:
    book_title: str
    chapter_label: str
    text: str
    citations: list[str] = field(default_factory=list)


@dataclass
class ContextResult:
    chunk_id: str
    chunks: list[Chunk]
    text: str
    citations: list[str] = field(default_factory=list)


class DocumentTools:
    """Tool implementations bound to one loaded engine."""

    def __init__(self, engine: RagEngine) -> None:
        self.engine = engine

    def search_documents(self, query: str, k: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("search query is empty")
        return self.engine.search(query, k=k)

    def expand_context(
        self, chunk_id: str, neighbours: int = 1
    ) -> ContextResult:
        """Return a chunk plus its neighbours in the same chapter."""
        if neighbours < 0:
            raise ValueError("neighbours cannot be negative")
        chunks = self.engine.chunks
        positions = {chunk.chunk_id: i for i, chunk in enumerate(chunks)}
        if chunk_id not in positions:
            raise ValueError(f"unknown chunk id: {chunk_id}")
        centre = positions[chunk_id]
        target = chunks[centre]
        selected = [
            chunk
            for chunk in chunks[
                max(0, centre - neighbours) : centre + neighbours + 1
            ]
            if chunk.book_title == target.book_title
            and chunk.chapter_label == target.chapter_label
        ]
        return ContextResult(
            chunk_id=chunk_id,
            chunks=selected,
            text=" ".join(chunk.text for chunk in selected),
            citations=[chunk.citation for chunk in selected],
        )

    def summarise_document(
        self,
        book: str,
        chapter: str | None = None,
        max_sentences: int = 5,
    ) -> SummaryResult:
        """Extractive summary of one book, or one chapter of it.

        Sentences are scored by the summed IDF weight of their content
        words, with a small bonus for early sentences, then presented in
        reading order with a citation each.
        """
        title = resolve_book_title(book)
        selected = [c for c in self.engine.chunks if c.book_title == title]
        chapter_label = "whole book"
        if chapter:
            wanted = _normalise_label(chapter)
            selected = [
                c
                for c in selected
                if _normalise_label(c.chapter_label) == wanted
                or _normalise_label(c.chapter_title) == wanted
            ]
            chapter_label = chapter.strip()
            if not selected:
                raise ValueError(f"no chapter matching {chapter!r} in {title}")
        if not selected:
            raise ValueError(f"no chunks found for {title}")

        weights = self.engine.index.term_weights()
        sentences: list[tuple[int, str, Chunk, set[str]]] = []
        seen: set[str] = set()
        order = 0
        for chunk in selected:
            for sentence in split_sentences(chunk.text):
                order += 1
                key = sentence.lower()
                first_alpha = next(
                    (char for char in sentence if char.isalpha()), ""
                )
                if (
                    key in seen
                    or not 8 <= len(sentence.split()) <= 45
                    or not first_alpha.isupper()
                ):
                    continue
                seen.add(key)
                words = content_words(sentence)
                if words:
                    sentences.append((order, sentence, chunk, words))
        # Words repeated across the chapter are its themes. Score by
        # theme strength, normalised so long sentences do not win by
        # bulk, with a small bonus for early sentences.
        frequency: Counter[str] = Counter()
        for _, _, _, words in sentences:
            frequency.update(words)
        scored: list[tuple[float, int, str, Chunk]] = []
        for order, sentence, chunk, words in sentences:
            score = sum(
                weights.get(w, 1.0) * (1 + frequency[w] ** 0.5)
                for w in words
            ) / (len(words) ** 0.5)
            score += 2.0 / (1 + order / 20)
            scored.append((score, order, sentence, chunk))
        if not scored:
            raise ValueError(f"nothing summarisable found in {title}")

        # Pick the best sentence from each segment of the chapter, so
        # the summary covers the beginning, middle and end instead of
        # clustering wherever the rarest words happen to be.
        picked_items: list[tuple[float, int, str, Chunk]] = []
        if scored:
            segment_size = max(1, len(scored) // max_sentences)
            for segment in range(max_sentences):
                pool = scored[
                    segment * segment_size : (segment + 1) * segment_size
                    if segment < max_sentences - 1
                    else len(scored)
                ]
                for item in sorted(pool, key=lambda x: x[0], reverse=True):
                    words = content_words(item[2])
                    if any(
                        len(words & content_words(other[2]))
                        / max(1, len(words | content_words(other[2])))
                        > 0.6
                        for other in picked_items
                    ):
                        continue
                    picked_items.append(item)
                    break
        picked = sorted(picked_items, key=lambda item: item[1])
        lines = []
        citations: list[str] = []
        for _, _, sentence, chunk in picked:
            lines.append(f"{sentence} ({chunk.citation})")
            if chunk.citation not in citations:
                citations.append(chunk.citation)
        return SummaryResult(
            book_title=title,
            chapter_label=chapter_label,
            text=" ".join(lines),
            citations=citations,
        )

    def corpus_stats(self) -> dict:
        return self.engine.stats()

    def calculator(self, expression: str) -> float:
        return safe_calculate(expression)


def resolve_book_title(book: str) -> str:
    lowered = book.strip().lower()
    for alias, title in _BOOK_ALIASES.items():
        if alias in lowered:
            return title
    raise ValueError(
        f"unknown book {book!r}. Known books: "
        "Alice's Adventures in Wonderland, The Time Machine, Frankenstein"
    )


def _normalise_label(label: str) -> str:
    label = label.strip().lower().replace(".", "")
    label = re.sub(r"\s+", " ", label)
    # Accept "chapter 5", "5" and "chapter v" style references alike.
    match = re.fullmatch(r"(?:chapter|letter)?\s*([0-9]+|[ivxlc]+)", label)
    if match:
        return match.group(1)
    return label


_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_OPERATORS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
}


def safe_calculate(expression: str) -> float:
    """Evaluate an arithmetic expression without ``eval``.

    Only numbers, + - * / // % **, parentheses, the constants pi and e,
    and sqrt/abs/min/max/round are allowed. Names, attributes, strings,
    subscripts and every other syntax are rejected.
    """
    expression = expression.strip()
    if not expression:
        raise ValueError("expression is empty")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("expression is too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"could not parse expression: {error.msg}") from error
    result = _evaluate(tree.body)
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise ValueError("expression did not produce a number")
    if not math.isfinite(result):
        raise ValueError("result is not a finite number")
    return float(result)


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float)
        ):
            raise ValueError("only numbers are allowed")
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ValueError(f"unknown name: {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub)
    ):
        value = _evaluate(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError("exponent is too large")
            if left == 0 and right < 0:
                raise ValueError("zero cannot be raised to a negative power")
            return left**right
        operator = _OPERATORS.get(type(node.op))
        if operator is None:
            raise ValueError("operator is not allowed")
        try:
            return operator(left, right)
        except ZeroDivisionError as error:
            raise ValueError("division by zero") from error
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("only simple maths functions are allowed")
        function = _FUNCTIONS.get(node.func.id)
        if function is None:
            raise ValueError(f"function is not allowed: {node.func.id}")
        arguments = [_evaluate(arg) for arg in node.args]
        try:
            return float(function(*arguments))
        except (ValueError, TypeError, ZeroDivisionError) as error:
            raise ValueError(f"bad arguments for {node.func.id}: {error}") from error
    raise ValueError(f"syntax is not allowed: {type(node).__name__}")


def format_number(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6g}"
