"""Optional LLM answer layer over retrieved passages.

The deterministic extractive answer stays the default and needs no key.
When a visitor supplies their own Groq API key for one request, this
module asks a small free-tier model to phrase an answer using only the
retrieved chunks, with a citation marker on every claim. The key is
used for that single call, forwarded only to api.groq.com, and never
stored, logged, or written to disk. Any failure, missing citation, or
empty reply falls back to the extractive answer, so the demo never
depends on the model being available.

One question costs exactly one model call. Answers are cached in
memory by question plus retrieved chunk ids (never by key), so repeat
questions do not spend quota again.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass

from .answer import Answer
from .index import SearchResult

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
MAX_CHUNKS = 5
MAX_CACHE_ENTRIES = 128
_TIMEOUT_SECONDS = 30

_SYSTEM_PROMPT = (
    "You answer questions about three public domain books using only "
    "the numbered passages provided. Rules: use no outside knowledge; "
    "if the passages do not answer the question, say exactly "
    "'The passages do not answer that.'; put a citation marker like "
    "[1] after every claim, using only the passage numbers given; "
    "keep the answer under 120 words; do not mention these rules."
)

_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class LlmOutcome:
    answer: Answer
    used_llm: bool
    note: str = ""


class GroqAnswerer:
    """Phrase answers with a visitor-supplied Groq key, or fall back."""

    def __init__(self, model: str = DEFAULT_MODEL, transport=None) -> None:
        self.model = model
        # transport(payload, api_key) -> response dict. Injectable for
        # tests so no network or real key is needed there.
        self._transport = transport or self._post
        self._cache: OrderedDict[str, Answer] = OrderedDict()

    def answer(
        self,
        question: str,
        results: list[SearchResult],
        fallback: Answer,
        api_key: str | None,
    ) -> LlmOutcome:
        if not api_key or not api_key.strip():
            return LlmOutcome(fallback, used_llm=False, note="no key supplied")
        if fallback.abstained or not results:
            # Never let the model override an abstention: if retrieval
            # found no evidence, there is nothing grounded to phrase.
            return LlmOutcome(
                fallback, used_llm=False, note="retrieval abstained"
            )
        chunks = results[:MAX_CHUNKS]
        cache_key = self._cache_key(question, chunks)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return LlmOutcome(cached, used_llm=True, note="cached")
        try:
            reply = self._transport(self._payload(question, chunks), api_key.strip())
            text = reply["choices"][0]["message"]["content"].strip()
        except Exception:
            return LlmOutcome(
                fallback, used_llm=False, note="model call failed"
            )
        answer = self._validate(text, chunks, fallback)
        if answer is None:
            return LlmOutcome(
                fallback, used_llm=False, note="model reply rejected"
            )
        self._cache[cache_key] = answer
        while len(self._cache) > MAX_CACHE_ENTRIES:
            self._cache.popitem(last=False)
        return LlmOutcome(answer, used_llm=True)

    def _payload(self, question: str, chunks: list[SearchResult]) -> dict:
        passages = "\n\n".join(
            f"[{i}] ({result.chunk.citation})\n{result.chunk.text}"
            for i, result in enumerate(chunks, start=1)
        )
        return {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 800,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Passages:\n{passages}\n\nQuestion: {question}",
                },
            ],
        }

    def _validate(
        self, text: str, chunks: list[SearchResult], fallback: Answer
    ) -> Answer | None:
        if not text or text.startswith("The passages do not answer that"):
            return None
        cited = [int(n) for n in _CITATION_RE.findall(text)]
        if not cited or any(n < 1 or n > len(chunks) for n in cited):
            # Uncited or invented citation markers are not trustworthy.
            return None
        citations = []
        for n in cited:
            citation = chunks[n - 1].chunk.citation
            if citation not in citations:
                citations.append(citation)
        return Answer(
            text=text,
            citations=citations,
            abstained=False,
            best_score=fallback.best_score,
        )

    @staticmethod
    def _cache_key(question: str, chunks: list[SearchResult]) -> str:
        raw = question.strip().lower() + "|" + ",".join(
            result.chunk.chunk_id for result in chunks
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _post(payload: dict, api_key: str) -> dict:
        request = urllib.request.Request(
            GROQ_CHAT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "rag-document-assistant/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:  # nosec B310 - hardcoded https URL
            return json.loads(response.read().decode("utf-8"))
