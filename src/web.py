"""Web UI and JSON API for the RAG document assistant.

Run locally with::

    uvicorn src.web:app --reload

The same app is what the free Render service runs (see ``render.yaml``).
The engine (download the public domain books, chunk them, build the
hybrid index) is built lazily on the first request that needs it, so
the health endpoint answers immediately even on a cold free instance.
No API key is required: answers are extractive by default, with an
optional visitor-supplied Groq key for a phrased answer.
"""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import Agent
from .engine import RagEngine
from .llm import GroqAnswerer

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=10)
    agent: bool = True
    # Optional visitor-supplied Groq key for one phrased answer. It is
    # forwarded to api.groq.com for that request only and never stored
    # or logged. Without it the deterministic extractive answer is used.
    groq_api_key: str | None = Field(default=None, max_length=200)


class EngineHolder:
    """Builds the engine once, on first use, in a thread-safe way."""

    def __init__(self, engine: RagEngine | None = None) -> None:
        self._engine = engine
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def get(self) -> RagEngine:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    self._engine = RagEngine.from_data_dir()
        return self._engine


def _source_payload(result) -> dict:
    chunk = result.chunk
    return {
        "score": round(result.score, 4),
        "tfidf_score": round(result.tfidf_score, 4),
        "bm25_score": round(result.bm25_score, 3),
        "dense_score": (
            round(result.dense_score, 4)
            if result.dense_score is not None
            else None
        ),
        "citation": chunk.citation,
        "chunk_id": chunk.chunk_id,
        "book": chunk.book_title,
        "chapter": chunk.chapter_label,
        "chapter_title": chunk.chapter_title,
        "text": chunk.text,
    }


def create_app(engine: RagEngine | None = None) -> FastAPI:
    """Build the FastAPI app. Tests inject a small in-memory engine."""
    holder = EngineHolder(engine)
    llm = GroqAnswerer()
    app = FastAPI(
        title="RAG Document Assistant",
        description=(
            "Ask questions over three public domain books. Retrieval is "
            "hybrid TF-IDF, BM25 and MiniLM embeddings, answers are "
            "extractive with citations by default, and a hand-coded "
            "agent loop can route requests to tools. An optional "
            "visitor-supplied Groq key phrases the answer from the "
            "retrieved passages instead."
        ),
        version="1.0.0",
    )

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(INDEX_HTML, media_type="text/html")

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "engine_loaded": holder.loaded}

    @app.get("/api/stats")
    def stats() -> dict:
        return holder.get().stats()

    @app.post("/api/ask")
    def ask(request: AskRequest) -> dict:
        engine = holder.get()
        question = request.question.strip()
        if request.agent:
            result = Agent(engine).run(question)
            answer_text = result.answer
            citations = result.citations
            answer_mode = "extractive"
            tools_used = {step.tool for step in result.steps}
            if request.groq_api_key and tools_used <= {
                "search_documents",
                "expand_context",
            }:
                asked = engine.ask(question, k=request.k)
                outcome = llm.answer(
                    question, asked.sources, asked.answer, request.groq_api_key
                )
                if outcome.used_llm:
                    answer_text = outcome.answer.text
                    citations = outcome.answer.citations
                    answer_mode = "llm"
            return {
                "mode": "agent",
                "question": question,
                "answer": answer_text,
                "answer_mode": answer_mode,
                "citations": citations,
                "abstained": not citations and not result.steps,
                "latency_ms": round(result.latency_ms, 1),
                "stopped_reason": result.stopped_reason,
                "steps": [
                    {
                        "index": step.index,
                        "tool": step.tool,
                        "arguments": step.arguments,
                        "reason": step.reason,
                        "summary": step.summary,
                        "latency_ms": round(step.latency_ms, 1),
                        "ok": step.ok,
                    }
                    for step in result.steps
                ],
                "sources": [],
            }
        result = engine.ask(question, k=request.k)
        outcome = llm.answer(
            question, result.sources, result.answer, request.groq_api_key
        )
        return {
            "mode": "search",
            "question": question,
            "answer": outcome.answer.text,
            "answer_mode": "llm" if outcome.used_llm else "extractive",
            "citations": outcome.answer.citations,
            "abstained": outcome.answer.abstained,
            "answerability": (
                round(result.answer.answerability, 3)
                if result.answer.answerability is not None
                else None
            ),
            "best_score": round(result.answer.best_score, 4),
            "latency_ms": round(result.latency_ms, 1),
            "steps": [],
            "sources": [_source_payload(source) for source in result.sources],
        }

    return app


app = create_app()
