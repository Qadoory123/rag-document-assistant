# RAG Document Assistant

A retrieval-augmented generation (RAG) document assistant with a hand-coded
agent loop. It answers questions over a small set of public domain books,
shows the passages it used as citations, and can call simple tools such as a
calculator and a document summariser.

Everything runs locally and for free. There is no paid API key: retrieval is
TF-IDF by default, answers are composed extractively from retrieved passages,
and an optional local embedding model or LLM can be plugged in later through
a small interface.

It downloads the books, chunks them, builds a TF-IDF index, answers
questions with cited passages, and runs a hand-coded agent loop that routes
requests to tools and logs every step, from the command line or the web UI.
Retrieval and abstention have been measured on a labelled question set
(below), including the parts that do not work well. Design notes are in
[docs/design.md](docs/design.md).

**Live demo:** https://rag-document-assistant-uyuv.onrender.com
(free instance, so the first visit after a quiet spell can take up to a
minute while it wakes up).

## Why this project

The idea comes from an AI engineering roadmap by @volkan.js: first build with
RAG and tools, then code your own agent loop instead of relying on a framework.
This repo does both in one small, readable codebase:

1. Ingest documents, split them into chunks, and index them.
2. Retrieve the most relevant chunks for a question.
3. Run a hand-coded agent loop that decides which tool to call
   (search, summarise, calculate), logs every step, and answers with citations.

## Knowledge base

Three public domain books from Project Gutenberg, downloaded by a script at
setup time rather than committed to this repo:

| Book | Author | Project Gutenberg |
| --- | --- | --- |
| Alice's Adventures in Wonderland | Lewis Carroll | [#11](https://www.gutenberg.org/ebooks/11) |
| The Time Machine | H. G. Wells | [#35](https://www.gutenberg.org/ebooks/35) |
| Frankenstein | Mary Shelley | [#84](https://www.gutenberg.org/ebooks/84) |

Sources and licence notes are in [data/SOURCES.md](data/SOURCES.md).


## How to run

Needs Python 3.10 or newer (developed and deployed on 3.12).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn src.web:app --reload   # web UI at http://127.0.0.1:8000, API docs at /docs
python -m src.cli --stats
python -m src.cli "What does the creature ask Frankenstein to make for him?"
python -m src.cli "Why does Alice follow the White Rabbit down the rabbit hole?"
python -m src.cli --agent "Summarise Frankenstein chapter 5"
python -m src.cli --agent "Why did Alice follow the White Rabbit, and calculate 191 + 234 + 543?"
```

The first run downloads the three books from Project Gutenberg into
`data/raw/` (gitignored, about 740 KB total). No API key is needed.
Optional dense retrieval with MiniLM is behind
`requirements-optional.txt` and is not used by default.

Tests and evaluation need the dev dependencies:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q   # 50 tests
python -m src.evaluate      # rewrites eval/results.json and docs/figures/
```

Example output (trimmed):

```text
What I ask of you is reasonable and moderate; I demand a creature of
another sex, but as hideous as myself... (Frankenstein, Chapter 17
[frankenstein:chapter-17:003])

Retrieved 5 chunks in 6.7 ms:
  0.102  Frankenstein, Chapter 24 [frankenstein:chapter-24:047]
  0.101  Frankenstein, Chapter 17 [frankenstein:chapter-17:003]
```

## Agent loop and tools

With `--agent`, a hand-coded loop plans and executes tool calls instead of
going straight to retrieval. There is no agent framework and no LLM in the
default path: a transparent rule-based planner routes each request, the
loop runs at most 5 steps, and every step is logged with its tool,
arguments, reason, result summary and latency.

Tools: `search_documents`, `expand_context` (neighbouring chunks around a
result), `summarise_document` (a book or one chapter, extractive with
citations), `calculator` (safe arithmetic parsed with the `ast` module,
never `eval`), and `corpus_stats`. Compound requests queue several tools
in order, and weak retrieval (top score under 0.12) triggers one context
expansion before answering.

Real example, run on 22 December 2026:

```text
$ python -m src.cli --agent "Why did Alice follow the White Rabbit, and calculate 191 + 234 + 543?"
... cited answer about the Rabbit ...
191 + 234 + 543 = 968

Agent steps (4.2 ms total):
1. search_documents(query='Why did Alice follow the White Rabbit', k=5) [ok, 1.7 ms] 5 chunks, best 0.173 (Alice's Adventures in Wonderland, Chapter I, Down the Rabbit-Hole [alice-s-adventures-in-wonderland:chapter-i:000])
   reason: question needs evidence from the books
2. calculator(expression='191 + 234 + 543') [ok, 0.1 ms] 191 + 234 + 543 = 968
   reason: request contains an arithmetic expression
```

Tool errors are logged and reported instead of crashing: asking for a
chapter that does not exist, or feeding the calculator code instead of
arithmetic, both fail cleanly in the step log.

## Corpus and performance (measured)

Measured on 21 and 22 December 2026 over the real downloaded corpus:

| Measure | Result |
| --- | --- |
| Chapters detected | 57 (Alice 12, The Time Machine 17 incl. Epilogue, Frankenstein 28 incl. 4 letters) |
| Chunks (180 words, 40 overlap) | 968 (Alice 191, The Time Machine 234, Frankenstein 543) |
| TF-IDF vocabulary (1-2 grams) | 60,109 terms |
| Index build (load, chunk, TF-IDF) | about 3.4 s |
| Query latency, median of 7 sample questions | 5.5 ms |
| Tests | 50 passed (`python -m pytest tests -q`, needs `requirements-dev.txt`) |

## Evaluation (measured)

A hand-labelled set of 38 questions in [eval/questions.json](eval/questions.json):
30 in-corpus questions (10 per book, each labelled with the chapter where
the answer evidence appears) and 8 out-of-corpus questions that should be
refused. Run it with `python -m src.evaluate` (needs `requirements-dev.txt`
for matplotlib). Full per-question results are in
[eval/results.json](eval/results.json). Measured 22 December 2026:

| Measure | Result |
| --- | --- |
| Hit@1 / Hit@3 / Hit@5 / Hit@10 (expected chapter retrieved) | 60.0% / 80.0% / 86.7% / 93.3% |
| Mean reciprocal rank | 0.711 |
| Top-1 book accuracy | 100% (30/30) |
| Expected terms present in the extractive answer | 55.6% on average |
| Answers carrying a citation | 100% of answered questions |
| In-corpus questions wrongly refused | 0% |
| Out-of-corpus questions correctly refused | 0% (0/8, see below) |
| Query latency, median / p95 over 38 questions | 3.5 ms / 3.7 ms |

![Chapter-level retrieval hit rate](docs/figures/retrieval-hit-at-k.png)

Per book (10 questions each):

| Book | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
| --- | --- | --- | --- | --- | --- |
| Alice's Adventures in Wonderland | 80% | 100% | 100% | 100% | 0.900 |
| Frankenstein | 50% | 80% | 80% | 100% | 0.654 |
| The Time Machine | 50% | 60% | 80% | 80% | 0.578 |

Alice retrieves best, Frankenstein is in the middle, and The Time Machine
is weakest: its narration repeats phrases like "the Time Traveller"
across chapters, so TF-IDF often ranks the framing chapters above the
chapter with the actual evidence.

The honest failure is abstention. At the current threshold (best chunk
score below 0.05), none of the 8 out-of-corpus questions is refused:
"What is the capital of France?" still returns Alice's "London is the
capital of Paris" joke, and "How do I bake a loaf of sourdough bread?"
matches Frankenstein's stolen loaf. The score distributions overlap too
much for one threshold to fix it. Refusing all 8 would need a threshold
near 0.12, which would also refuse about 37% of answerable questions.
The threshold is left at 0.05 and the trade-off is documented rather
than tuned away on 8 questions; better abstention needs a stronger
signal than the raw cosine score.

![Retrieval scores for answerable and unanswerable questions](docs/figures/score-distribution.png)

![Abstention threshold trade-off](docs/figures/threshold-sweep.png)

## Limitations

Extractive answers quote sentences rather than
paraphrasing, so some answers are partial (the 55.6% expected-term
figure), "Who are the Morlocks and where do they live?" retrieves action
scenes instead of the explanation chapter, "How does Victor Frankenstein
bring his creature to life?" gets weak passages because the novel itself
never explains the method, and whole-book summaries are extractive
sentence picks, so they read as highlights rather than a fluent synopsis.

## Web UI and API

`src/web.py` is a small FastAPI app serving a single-page interface
(`static/index.html`, no build step and no external assets) plus a JSON API:

| Route | What it does |
| --- | --- |
| `GET /` | the web UI: ask a question, toggle agent mode, see citations, retrieved passages and the agent step log |
| `GET /api/health` | `{"status": "ok", "engine_loaded": ...}`, answers before the index is built |
| `GET /api/stats` | book, chapter, chunk and vocabulary counts |
| `POST /api/ask` | `{"question": "...", "agent": true, "k": 5}` returns the answer, citations, latency, and either agent steps or retrieved sources with scores |

The engine is built lazily on the first request that needs it: the books
download from Project Gutenberg, then chunking and TF-IDF indexing take a
few seconds. Questions are capped at 500 characters and `k` at 10.
`render.yaml` describes a free Render web service running the same app,
with `/api/health` as the health check. Free instances sleep when idle,
so the first visit after a quiet spell can take up to a minute.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Project Gutenberg books] --> B[Loader: strip header, split chapters]
        B --> C[Chunker: 180 words, 40 overlap]
        C --> D[TF-IDF index, 968 chunks]
    end
    subgraph Asking
        Q[CLI or web UI question] --> E[Agent loop, max 5 steps, every step logged]
        E -->|search_documents / expand_context| D
        E -->|summarise_document| F[Extractive summariser]
        E -->|calculator| G[Safe AST calculator]
        E -->|corpus_stats| D
        D --> H[Top-k chunks with scores]
        H --> I[Extractive answer composer]
        F --> J[Answer with citations]
        G --> J
        I --> J
    end
    subgraph Offline
        K[38 labelled questions] --> L[src/evaluate.py]
        L --> M[Metrics, results.json, figures]
    end
    D -.-> L
```

Full design notes, including chunking parameters, the agent loop contract, and
the evaluation plan, are in [docs/design.md](docs/design.md).

## Repo layout

```text
src/
  loader.py    download books, strip Gutenberg header/footer, split chapters
  chunker.py   180-word chunks, 40-word overlap, sentence snapping
  index.py     TF-IDF index (default) and optional MiniLM dense index
  answer.py    extractive answer composer with citations, Generator hook
  engine.py    corpus to chunks to index to cited answer
  tools.py     search, context expansion, summariser, calculator, stats
  agent.py     hand-coded loop, rule-based planner, step logging
  cli.py       python -m src.cli "your question" (add --agent for the loop)
  evaluate.py  labelled evaluation, metrics and figures (python -m src.evaluate)
  web.py       FastAPI web UI and JSON API (uvicorn src.web:app)
tests/         loader, chunker, engine, tools, agent, evaluation and web tests
static/        single-page web UI served by src/web.py
render.yaml    free Render web service blueprint for the live demo
eval/          labelled questions and measured results (JSON)
docs/figures/  evaluation charts used in this README
data/SOURCES.md  corpus sources and licences
docs/design.md   architecture and design notes
```

## Licence

Code in this repo is MIT licensed, see [LICENSE](LICENSE). The books are
public domain in the USA via Project Gutenberg and are fetched at setup time,
not redistributed here.
