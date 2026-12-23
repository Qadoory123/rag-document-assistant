"""Web UI and JSON API for the RAG document assistant.

Run locally with::

    uvicorn src.web:app --reload

The same app is what the free Render service runs (see ``render.yaml``).
The engine (download the public domain books, chunk them, build the
TF-IDF index) is built lazily on the first request that needs it, so
the health endpoint answers immediately even on a cold free instance.
No API key and no paid service are involved: answers are extractive
and citations point back to the retrieved passages.
"""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import Agent
from .engine import RagEngine

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=10)
    agent: bool = True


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
    app = FastAPI(
        title="RAG Document Assistant",
        description=(
            "Ask questions over three public domain books. Retrieval is "
            "TF-IDF, answers are extractive with citations, and a "
            "hand-coded agent loop can route requests to tools."
        ),
        version="0.5.0",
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
            return {
                "mode": "agent",
                "question": question,
                "answer": result.answer,
                "citations": result.citations,
                "abstained": not result.citations and not result.steps,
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
        return {
            "mode": "search",
            "question": question,
            "answer": result.answer.text,
            "citations": result.answer.citations,
            "abstained": result.answer.abstained,
            "best_score": round(result.answer.best_score, 4),
            "latency_ms": round(result.latency_ms, 1),
            "steps": [],
            "sources": [_source_payload(source) for source in result.sources],
        }

    return app


app = create_app()
