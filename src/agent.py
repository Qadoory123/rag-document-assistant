"""Hand-coded agent loop with a transparent rule-based planner.

No agent framework and no LLM in the default path. The planner reads the
request, decides which tools to call and in what order, and the loop
executes them one step at a time under a hard step cap. Every step is
logged with its tool, arguments, result summary and latency, so a reader
can see exactly what the agent did and why. An LLM planner could later
implement the same ``Planner`` interface.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from .engine import RagEngine
from .index import SearchResult
from .tools import ContextResult, DocumentTools, SummaryResult, format_number

MAX_STEPS = 5
# Answerability probability below this (but still answerable) counts as
# weak evidence, so the planner pulls in neighbouring chunks first.
EXPAND_BELOW_PROBABILITY = 0.65


@dataclass
class Action:
    tool: str
    arguments: dict
    reason: str


@dataclass
class StepLog:
    index: int
    tool: str
    arguments: dict
    reason: str
    summary: str
    latency_ms: float
    ok: bool = True


@dataclass
class AgentState:
    request: str
    steps: list[StepLog] = field(default_factory=list)
    search_results: list[SearchResult] = field(default_factory=list)
    search_query: str = ""
    context: ContextResult | None = None
    summary: SummaryResult | None = None
    calculations: list[tuple[str, float]] = field(default_factory=list)
    stats: dict | None = None
    errors: list[str] = field(default_factory=list)
    planned: list[Action] | None = None


@dataclass
class AgentResult:
    request: str
    answer: str
    citations: list[str]
    steps: list[StepLog]
    stopped_reason: str
    latency_ms: float

    @property
    def tools_used(self) -> list[str]:
        return [step.tool for step in self.steps]

    def format_log(self) -> str:
        lines = []
        for step in self.steps:
            arguments = ", ".join(
                f"{key}={value!r}" for key, value in step.arguments.items()
            )
            status = "ok" if step.ok else "failed"
            lines.append(
                f"{step.index}. {step.tool}({arguments}) "
                f"[{status}, {step.latency_ms:.1f} ms] {step.summary}"
            )
            lines.append(f"   reason: {step.reason}")
        return "\n".join(lines)


class Planner(Protocol):
    def next_action(self, state: AgentState) -> Action | None:
        """Return the next tool call, or None to finish."""
        ...


_SUMMARISE_RE = re.compile(r"\b(summarise|summarize|summary)\b", re.IGNORECASE)
_STATS_RE = re.compile(
    r"\b(corpus stats|statistics|stats|how many (books|chapters|chunks|words))\b",
    re.IGNORECASE,
)
_CALCULATE_RE = re.compile(r"\b(calculate|compute|work out)\b", re.IGNORECASE)
_EXPAND_RE = re.compile(
    r"\b(expand( the)? context|more context|surrounding context|"
    r"context around)\b",
    re.IGNORECASE,
)
_CHUNK_ID_RE = re.compile(r"\b[a-z][a-z-]*:[a-z0-9-]+:\d{3}\b")
_CHAPTER_RE = re.compile(
    r"\b(chapter|letter)\s+([0-9]+|[ivxlc]+)\b", re.IGNORECASE
)
# An arithmetic run: starts with a digit or bracket, then digits,
# operators, brackets, dots, spaces and the allowed function names.
_EXPRESSION_RE = re.compile(
    r"(?:sqrt|abs|min|max|round|pi|e|\(|\d)"
    r"[0-9a-z\s\.\+\-\*/%\(\),]*"
    r"(?:\d|\))",
    re.IGNORECASE,
)
_BOOK_HINTS = ("alice", "wonderland", "time machine", "frankenstein")


class RuleBasedPlanner:
    """Deterministic planner: route by what the request asks for.

    The agent attaches the engine so the planner can check
    answerability before deciding on context expansion.

    Compound requests queue one action per intent, in the order the
    intents appear. A plain question searches first, and weak retrieval
    triggers one context expansion before answering.
    """

    engine: RagEngine | None = None

    def _verdict(self, state: AgentState):
        if self.engine is None or not state.search_results:
            return None
        return self.engine.answerability(
            state.search_query or state.request, state.search_results
        )

    def next_action(self, state: AgentState) -> Action | None:
        if state.planned is None:
            state.planned = self._initial_plan(state.request)
        done = {(step.tool, str(sorted(step.arguments.items())))
                for step in state.steps}
        while state.planned:
            action = state.planned.pop(0)
            signature = (action.tool, str(sorted(action.arguments.items())))
            if signature not in done:
                return action
        return self._follow_up(state)

    def _initial_plan(self, request: str) -> list[Action]:
        lowered = request.lower()
        found: list[tuple[int, Action]] = []

        summarise = _SUMMARISE_RE.search(request)
        if summarise:
            book = next(
                (hint for hint in _BOOK_HINTS if hint in lowered), ""
            )
            chapter_match = _CHAPTER_RE.search(request)
            chapter = (
                f"{chapter_match.group(1)} {chapter_match.group(2)}"
                if chapter_match
                else None
            )
            found.append(
                (
                    summarise.start(),
                    Action(
                        "summarise_document",
                        {"book": book, "chapter": chapter},
                        "request asks for a summary",
                    ),
                )
            )

        stats = _STATS_RE.search(request)
        if stats:
            found.append(
                (
                    stats.start(),
                    Action(
                        "corpus_stats",
                        {},
                        "request asks about the corpus size",
                    ),
                )
            )

        expression = _extract_expression(request)
        if expression is None and _CALCULATE_RE.search(request):
            # Route it to the calculator anyway so invalid or unsafe
            # input fails there and is logged, instead of searching.
            remainder = _CALCULATE_RE.split(request, maxsplit=1)[-1]
            expression = remainder.strip(" :?") or request
        if expression:
            calculate = _CALCULATE_RE.search(request)
            found.append(
                (
                    calculate.start() if calculate else 0,
                    Action(
                        "calculator",
                        {"expression": expression},
                        "request contains an arithmetic expression",
                    ),
                )
            )

        chunk_id = _CHUNK_ID_RE.search(request)
        if chunk_id and _EXPAND_RE.search(request):
            found.append(
                (
                    _EXPAND_RE.search(request).start(),
                    Action(
                        "expand_context",
                        {"chunk_id": chunk_id.group(0)},
                        "request names a chunk and asks for its context",
                    ),
                )
            )

        # Search unless another tool fully covers the request. A summary,
        # stats or calculation request on its own needs no search, but a
        # question combined with one of them still does.
        explicit_search = re.search(
            r"\b(search|find|look up)\b", lowered
        )
        question_like = bool(
            re.search(
                r"\b(what|who|why|how|when|where|which|did|does|is|are)\b",
                lowered,
            )
        )
        covered = bool(found) and not explicit_search
        # A compound request such as "Why did Alice follow the Rabbit,
        # and calculate 191 + 234?" needs search as well as the other
        # tool. A question clause outside the other intent means search.
        compound_question = False
        if covered and question_like:
            for keyword in (_CALCULATE_RE, _SUMMARISE_RE, _STATS_RE):
                match = keyword.search(request)
                if match and re.search(
                    r"\b(what|who|why|how|when|where|which)\b",
                    request[: match.start()].lower(),
                ):
                    # "How many chunks" is the stats intent itself.
                    prefix = request[: match.start()].lower()
                    if not prefix.strip().endswith("how many"):
                        compound_question = True
        if explicit_search or not found or (question_like and not covered) or compound_question:
            query = _search_query(request)
            found.append(
                (
                    explicit_search.start() if explicit_search else 0,
                    Action(
                        "search_documents",
                        {"query": query, "k": 5},
                        "question needs evidence from the books",
                    ),
                )
            )

        found.sort(key=lambda item: item[0])
        return [action for _, action in found]

    def _follow_up(self, state: AgentState) -> Action | None:
        already = {step.tool for step in state.steps}
        if (
            "search_documents" in already
            and "expand_context" not in already
            and state.search_results
        ):
            best = state.search_results[0]
            explicit = bool(_EXPAND_RE.search(state.request))
            verdict = self._verdict(state)
            weak = (
                verdict is not None
                and verdict.should_answer
                and verdict.probability < EXPAND_BELOW_PROBABILITY
            )
            if explicit or weak:
                reason = (
                    "request asks for more context around the best chunk"
                    if explicit
                    else (
                        "answerability is borderline "
                        f"({verdict.probability:.2f}), so pull in "
                        "neighbouring chunks before answering"
                    )
                )
                return Action(
                    "expand_context",
                    {"chunk_id": best.chunk.chunk_id},
                    reason,
                )
        return None


def _extract_expression(request: str) -> str | None:
    calculate = _CALCULATE_RE.search(request)
    search_from = calculate.end() if calculate else 0
    match = _EXPRESSION_RE.search(request, search_from)
    if not match:
        return None
    expression = match.group(0).strip(" .,?")
    # A bare number is not a calculation, and chapter numbers in a
    # summary request must not route to the calculator.
    if not re.search(r"\d\s*[-+*/%]\s*\(?\d", expression) and not re.search(
        r"\b(sqrt|abs|min|max|round)\s*\(", expression, re.IGNORECASE
    ):
        return None
    if calculate is None and _SUMMARISE_RE.search(request):
        return None
    return expression.replace("^", "**")


def _search_query(request: str) -> str:
    query = request
    # Drop trailing calculator and summary clauses from compound
    # requests so retrieval sees the actual question.
    query = re.split(
        r"\b(?:and\s+)?(?:calculate|compute|work out)\b",
        query,
        flags=re.IGNORECASE,
    )[0]
    query = re.sub(
        r"^\s*(search|find|look up)( for)?\s+", "", query, flags=re.IGNORECASE
    )
    return re.sub(r"[,\s]+(?:and)?$", "", query.strip(" .?")) or request.strip()


class Agent:
    """The loop: plan, call a tool, log the step, repeat, then answer."""

    def __init__(
        self,
        engine: RagEngine,
        planner: Planner | None = None,
        max_steps: int = MAX_STEPS,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.engine = engine
        self.tools = DocumentTools(engine)
        self.planner: Planner = planner or RuleBasedPlanner()
        if isinstance(self.planner, RuleBasedPlanner):
            self.planner.engine = engine
        self.max_steps = max_steps

    def run(self, request: str) -> AgentResult:
        started = time.perf_counter()
        state = AgentState(request=request.strip())
        if not state.request:
            raise ValueError("request is empty")
        stopped_reason = "planner finished"

        while True:
            action = self.planner.next_action(state)
            if action is None:
                break
            if len(state.steps) >= self.max_steps:
                stopped_reason = f"step limit reached ({self.max_steps})"
                break
            self._execute(state, action)

        answer, citations = self._compose(state)
        if stopped_reason.startswith("step limit"):
            answer += (
                f"\n\nStopped at the {self.max_steps}-step limit before "
                "the planner finished."
            )
        return AgentResult(
            request=state.request,
            answer=answer,
            citations=citations,
            steps=state.steps,
            stopped_reason=stopped_reason,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _execute(self, state: AgentState, action: Action) -> None:
        started = time.perf_counter()
        ok = True
        try:
            summary = self._dispatch(state, action)
        except Exception as error:  # tool errors are logged, not fatal
            ok = False
            summary = f"error: {error}"
            state.errors.append(f"{action.tool}: {error}")
        state.steps.append(
            StepLog(
                index=len(state.steps) + 1,
                tool=action.tool,
                arguments=dict(action.arguments),
                reason=action.reason,
                summary=summary,
                latency_ms=(time.perf_counter() - started) * 1000,
                ok=ok,
            )
        )

    def _dispatch(self, state: AgentState, action: Action) -> str:
        args = action.arguments
        if action.tool == "search_documents":
            results = self.tools.search_documents(
                args["query"], k=args.get("k", 5)
            )
            state.search_results = results
            state.search_query = args["query"]
            if not results:
                return "no chunks matched"
            best = results[0]
            return (
                f"{len(results)} chunks, best {best.score:.3f} "
                f"({best.chunk.citation})"
            )
        if action.tool == "expand_context":
            context = self.tools.expand_context(
                args["chunk_id"], neighbours=args.get("neighbours", 1)
            )
            state.context = context
            return (
                f"{len(context.chunks)} chunks around {context.chunk_id}"
            )
        if action.tool == "summarise_document":
            summary = self.tools.summarise_document(
                args.get("book", ""), chapter=args.get("chapter")
            )
            state.summary = summary
            return (
                f"summary of {summary.book_title}, "
                f"{summary.chapter_label}, "
                f"{len(summary.citations)} citations"
            )
        if action.tool == "calculator":
            value = self.tools.calculator(args["expression"])
            state.calculations.append((args["expression"], value))
            return f"{args['expression']} = {format_number(value)}"
        if action.tool == "corpus_stats":
            state.stats = self.tools.corpus_stats()
            return (
                f"{state.stats['books']} books, "
                f"{state.stats['chapters']} chapters, "
                f"{state.stats['chunks']} chunks"
            )
        raise ValueError(f"unknown tool: {action.tool}")

    def _compose(self, state: AgentState) -> tuple[str, list[str]]:
        sections: list[str] = []
        citations: list[str] = []

        if state.search_results or state.search_query:
            results = list(state.search_results)
            if state.context and results:
                known = {r.chunk.chunk_id for r in results}
                neighbour_score = results[0].score * 0.9
                for chunk in state.context.chunks:
                    if chunk.chunk_id not in known:
                        results.append(
                            SearchResult(chunk=chunk, score=neighbour_score)
                        )
            query = state.search_query or state.request
            verdict = self.engine.answerability(query, results)
            answer = self.engine.generator.generate(
                query, results, should_answer=verdict.should_answer
            )
            answer.answerability = verdict.probability
            sections.append(answer.text)
            citations.extend(answer.citations)

        if state.summary:
            sections.append(
                f"Summary of {state.summary.book_title} "
                f"({state.summary.chapter_label}): {state.summary.text}"
            )
            citations.extend(state.summary.citations)

        if state.context and not state.search_results:
            sections.append(
                f"Context around {state.context.chunk_id}: "
                f"{state.context.text}"
            )
            citations.extend(state.context.citations)

        for expression, value in state.calculations:
            sections.append(f"{expression} = {format_number(value)}")

        if state.stats:
            stats = state.stats
            per_book = ", ".join(
                f"{title}: {count}"
                for title, count in stats["chunks_per_book"].items()
            )
            sections.append(
                f"The corpus has {stats['books']} books, "
                f"{stats['chapters']} chapters and {stats['chunks']} "
                f"chunks ({per_book}), with a TF-IDF vocabulary of "
                f"{stats['vocabulary_size']:,} terms."
            )

        if state.errors:
            note = "Some steps failed: " + "; ".join(state.errors)
            sections.append(note if sections else f"I could not complete that. {note}")
        if not sections:
            sections.append("I do not know how to handle that request.")

        unique_citations = list(dict.fromkeys(citations))
        return "\n\n".join(sections), unique_citations
