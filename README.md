# RAG Document Assistant

A retrieval-augmented generation (RAG) document assistant with a hand-coded
agent loop. It answers questions over three public domain books, shows the
passages it used as citations, refuses questions the books cannot answer,
and can call simple tools such as a calculator and a document summariser.

Retrieval is hybrid: TF-IDF, stemmed BM25, and MiniLM sentence embeddings
run through ONNX Runtime are fused with reciprocal rank fusion, then the
top results are diversified across chapters. Answers are extractive and
cited by default, so no API key is needed. A visitor can optionally supply
their own Groq key for one phrased answer grounded in the retrieved
passages, with the extractive answer as fallback.

**Live demo:** https://rag-document-assistant-uyuv.onrender.com
(free instance, so the first visit after a quiet spell can take up to a
minute while it wakes up).

Design notes are in [docs/design.md](docs/design.md).

## Why this project

The idea comes from an AI engineering roadmap by @volkan.js: first build
with RAG and tools, then code your own agent loop instead of relying on a
framework. This repo does both in one small, readable codebase:

1. Ingest documents, split them into chunks, and index them.
2. Retrieve the most relevant chunks for a question with three signals.
3. Check whether the evidence can answer the question at all.
4. Run a hand-coded agent loop that decides which tool to call
   (search, summarise, calculate), logs every step, and answers with
   citations.

## Knowledge base

Three public domain books from Project Gutenberg, downloaded by a script
at setup time rather than committed to this repo:

| Book | Author | Project Gutenberg |
| --- | --- | --- |
| Alice's Adventures in Wonderland | Lewis Carroll | [#11](https://www.gutenberg.org/ebooks/11) |
| The Time Machine | H. G. Wells | [#35](https://www.gutenberg.org/ebooks/35) |
| Frankenstein | Mary Shelley | [#84](https://www.gutenberg.org/ebooks/84) |

Sources and licence notes are in [data/SOURCES.md](data/SOURCES.md).
Measured corpus: 57 chapters and 968 chunks of 180 words with 40 words of
overlap (Alice 191, The Time Machine 234, Frankenstein 543).

## How retrieval works

Three rankings of the same 968 chunks are fused with equal-weight
reciprocal rank fusion (k=60, depth 50):

- TF-IDF cosine, word 1-2 grams, English stop words, sublinear term
  frequency (scikit-learn).
- BM25 over lightly stemmed tokens, implemented in `src/index.py`, so
  word forms match ("capitalists" finds "capitalist").
- Dense embeddings from `sentence-transformers/all-MiniLM-L6-v2`
  (Apache 2.0, 384 dimensions). Chunk embeddings are precomputed and
  shipped in `data/embeddings.npz` (about 0.7 MB), so the live instance
  only encodes the question. The quantised ONNX model (about 23 MB)
  downloads to a local cache on first use. If it cannot load, retrieval
  falls back to the two lexical signals and keeps working.

A greedy chapter-diversification step then penalises repeat chunks from
the same chapter, so neighbouring passages do not crowd out the chapter
that answers the question. This raised Hit@5 and MRR on both labelled
sets.

Alternatives measured and rejected: a cross-encoder reranker
(`cross-encoder/ms-marco-MiniLM-L6-v2`, quantised ONNX) ranked worse than
the fusion on both sets and took about 2.8 seconds per query on a small
CPU. Static Model2Vec embeddings and LSA also ranked below MiniLM in the
fusion. Character TF-IDF had good Hit@1 on held-out questions but weaker
Hit@5 and higher latency.

## Answering and abstention

The default answer quotes the best matching sentences from the retrieved
chunks, each with a citation (book, chapter, chunk id). Before answering,
an answerability check estimates whether the books can answer the
question. It is a small logistic model over evidence features: TF-IDF
score and gap, IDF-weighted query-term coverage in the top chunks,
out-of-vocabulary mass, absent capitalised entities, normalised BM25
strength, signal agreement, and dense similarity. A year or number that
never appears in the corpus is refused directly. The weights were trained
on the original 38-question set and are stored as inspectable constants
in `src/answerability.py`. Questions scoring below 0.35 probability are
refused instead of answered from topical passages.

With a visitor-supplied Groq key, `openai/gpt-oss-20b` phrases the answer
from the top five retrieved passages only, one model call per uncached
question. Replies with no citation marker, invented citation numbers, or
a "passages do not answer" response are rejected and the extractive
answer is used. The key is forwarded only to `api.groq.com` for that
request. It is never stored, logged, or put in a cache key, and no owner
key exists in the repo or hosting environment.

## How to run

Needs Python 3.10 or newer (developed and deployed on 3.12).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn src.web:app --reload   # web UI at http://127.0.0.1:8000, API docs at /docs
python -m src.cli --stats
python -m src.cli "Why does Alice follow the White Rabbit down the rabbit hole?"
python -m src.cli "What is the capital of France?"
python -m src.cli --agent "Summarise Frankenstein chapter 5"
python -m src.cli --agent "Why did Alice follow the White Rabbit, and calculate 191 + 234 + 543?"
```

The first run downloads the three books from Project Gutenberg into
`data/raw/` (gitignored, about 740 KB total) and the quantised MiniLM
model into a local cache. No API key is needed. To regenerate the shipped
chunk embeddings after changing the corpus or chunking, run
`python -m src.build_embeddings`.

Tests and evaluation need the dev dependencies:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q   # 61 tests
python -m src.evaluate      # rewrites eval/results.json and docs/figures/
```

## Agent loop and tools

With `--agent`, a hand-coded loop plans and executes tool calls instead
of going straight to retrieval. There is no agent framework: a
transparent rule-based planner routes each request, the loop runs at most
5 steps, and every step is logged with its tool, arguments, reason,
result summary and latency.

Tools: `search_documents`, `expand_context` (neighbouring chunks around a
result), `summarise_document` (a book or one chapter, extractive with
citations), `calculator` (safe arithmetic parsed with the `ast` module,
never `eval`), and `corpus_stats`. Compound requests queue several tools
in order. When the answerability probability is below 0.65 but still
answerable, the agent expands context around the best chunk before
answering.

Tool errors are logged and reported instead of crashing: asking for a
chapter that does not exist, or feeding the calculator code instead of
arithmetic, both fail cleanly in the step log.

## Evaluation (measured)

Three labelled sets, all in `eval/`:

- Original set, 38 questions: 30 in-corpus (10 per book, labelled with
  the chapter holding the answer evidence) and 8 out-of-corpus.
- Held-out set, 42 questions: 30 in-corpus and 12 out-of-corpus, written
  before the new retrieval stack was tuned. It was not used to train the
  answerability model. Candidate stacks were compared on both sets, so
  it is a generalisation check, not a fully untouched test set.
- Near-miss set, 8 questions: the entity is in the books but the asked
  fact is absent, for example Alice's surname and the creature's name.

Run `python -m src.evaluate` to reproduce. Full per-question results are
in [eval/results.json](eval/results.json). Measured 29 December 2026:

| Measure | Original set | Held-out set |
| --- | --- | --- |
| Hit@1 / Hit@3 / Hit@5 / Hit@10 | 73.3% / 90.0% / 93.3% / 96.7% | 60.0% / 83.3% / 86.7% / 90.0% |
| Hit@5 Wilson 95% interval | 78.7% to 98.2% | 70.3% to 94.7% |
| Mean reciprocal rank | 0.811 | 0.717 |
| Top-1 book accuracy | 100% (30/30) | 96.7% (29/30) |
| Expected terms present in the extractive answer | 55.6% on average | 56.7% on average |
| Answers carrying a citation | 100% of answered questions | 100% of answered questions |
| In-corpus questions wrongly refused | 0% | 0% |
| Out-of-corpus questions correctly refused | 87.5% (7/8) | 91.7% (11/12) |
| Query latency, median / p95 | 21.9 ms / 51.7 ms | 23.9 ms / 68.3 ms |

Near-miss questions are the honest weak spot: only 1 of 8 is refused.
The other 7 get topical but non-answering passages, because the entity
and vocabulary really are in the books. Far out-of-corpus questions are
mostly refused on these sets (7 of 8 and 11 of 12, with no in-corpus
question wrongly refused), near-miss questions are not.

For comparison, the previous TF-IDF-only system measured Hit@5 86.7% and
MRR 0.711 on the original set, Hit@5 80.0% and MRR 0.547 on the held-out
set, and refused 0 of 8 out-of-corpus questions. The trade-off is
latency: median query time rose from about 3.5 ms to about 22 ms
because each question is encoded by the embedding model. Index build
including model load took about 2.2 seconds locally with the model
already cached.

![Chapter-level retrieval hit rate](docs/figures/retrieval-hit-at-k.png)

Per book, original set (10 questions each):

| Book | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
| --- | --- | --- | --- | --- | --- |
| Alice's Adventures in Wonderland | 100% | 100% | 100% | 100% | 1.000 |
| Frankenstein | 60% | 90% | 100% | 100% | 0.725 |
| The Time Machine | 60% | 80% | 80% | 90% | 0.714 |

Per book, held-out set (10 questions each):

| Book | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
| --- | --- | --- | --- | --- | --- |
| Alice's Adventures in Wonderland | 80% | 100% | 100% | 100% | 0.900 |
| Frankenstein | 20% | 50% | 70% | 80% | 0.389 |
| The Time Machine | 70% | 90% | 90% | 90% | 0.800 |

Frankenstein held-out questions are the hardest. Several ask about
letters and family history, where similar names and repeated narration
rank framing passages above the evidence chapter. Hard questions with
rank missing or worse than 5 are listed per set in `eval/results.json`.

![Answerability probability for answerable and unanswerable questions](docs/figures/score-distribution.png)

![Refusal threshold trade-off](docs/figures/threshold-sweep.png)

## Limitations

- Near-miss abstention is weak: 1 of 8 refused. Do not treat a cited
  answer as proof the books contain the asked fact.
- Extractive answers quote sentences rather than paraphrasing, so some
  answers are partial (the 56.7% expected-term figure). Whole-book
  summaries are extractive sentence picks, so they read as highlights
  rather than a fluent synopsis.
- "How does Victor Frankenstein bring his creature to life?" gets weak
  passages because the novel itself never explains the method.
- The labelled sets are small, so the Wilson intervals above are wide.
  Chapter-level labels also reward retrieving the right chapter, not
  necessarily the exact answering sentence.
- The optional LLM layer can phrase a wrong-chapter retrieval fluently.
  Citation validation checks markers exist and point at real chunks. It
  cannot prove every claim is supported.
- Free hosting sleeps when idle and the first engine build downloads the
  books and embedding model, so a cold start can take up to a minute.

## Web UI and API

`src/web.py` is a small FastAPI app serving a single-page interface
(`static/index.html`, no build step and no external assets) plus a JSON
API:

| Route | What it does |
| --- | --- |
| `GET /` | the web UI: ask a question, toggle agent mode, optional visitor Groq key field, citations, retrieved passages and the agent step log |
| `GET /api/health` | `{"status": "ok", "engine_loaded": ...}`, answers before the index is built |
| `GET /api/stats` | book, chapter, chunk and vocabulary counts, plus whether dense retrieval loaded, which model variant, and the load error if it did not |
| `POST /api/ask` | `{"question": "...", "agent": true, "k": 5}` returns the answer, answer mode, citations, answerability, latency, and either agent steps or retrieved sources with per-signal scores. Add `"groq_api_key"` for one phrased answer with your own key. |

The engine is built lazily on the first request that needs it. Questions
are capped at 500 characters and `k` at 10. `render.yaml` describes a
free Render web service running the same app, with `/api/health` as the
health check.

## Quality checks

GitHub Actions runs on every push and pull request, free for this public
repo:

- Ruff lint on `src/` and `tests/`.
- 61 tests on Python 3.10 and 3.12, including Hypothesis property tests
  for score bounds and answerability probability bounds, with a 70%
  coverage gate (measured 77%).
- Bandit security scan and pip-audit dependency audit.
- Dependabot updates for pip and GitHub Actions.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Project Gutenberg books] --> B[Loader: strip header, split chapters]
        B --> C[Chunker: 180 words, 40 overlap]
        C --> D[TF-IDF index]
        C --> E[Stemmed BM25 index]
        C --> F[Precomputed MiniLM embeddings]
    end
    subgraph Asking
        Q[CLI or web UI question] --> G[Agent loop, max 5 steps, every step logged]
        G --> H[Reciprocal rank fusion]
        D --> H
        E --> H
        F --> H
        H --> I[Chapter diversification]
        I --> J[Answerability check]
        J -->|refuse| K[Say it does not know]
        J -->|answer| L[Extractive cited answer]
        L --> M[Optional visitor-key LLM phrasing]
        G --> N[Calculator and summariser tools]
    end
    subgraph Offline
        O[Original, held-out and near-miss sets] --> P[src/evaluate.py]
        P --> R[Metrics, results.json, figures]
    end
```

Full design notes are in [docs/design.md](docs/design.md).

## Repo layout

```text
src/
  loader.py          download books, strip Gutenberg header/footer, split chapters
  chunker.py         180-word chunks, 40-word overlap, sentence snapping
  text.py            shared tokenisation and light stemmer
  index.py           TF-IDF, stemmed BM25, ONNX MiniLM, RRF fusion
  answerability.py   evidence features and refusal probability
  answer.py          extractive answer composer with citations
  llm.py             optional visitor-key Groq phrasing with fallback
  build_embeddings.py  regenerate data/embeddings.npz
  engine.py          corpus to chunks to index to cited answer
  tools.py           search, context expansion, summariser, calculator, stats
  agent.py           hand-coded loop, rule-based planner, step logging
  cli.py             python -m src.cli "your question" (add --agent for the loop)
  evaluate.py        labelled evaluation, metrics and figures
  web.py             FastAPI web UI and JSON API (uvicorn src.web:app)
tests/               61 tests, including property tests
static/              single-page web UI served by src/web.py
render.yaml          free Render web service blueprint for the live demo
eval/                labelled questions and measured results (JSON)
docs/figures/        evaluation charts used in this README
data/SOURCES.md      corpus sources and licences
data/embeddings.npz  precomputed MiniLM chunk embeddings
docs/design.md       architecture and design notes
.github/workflows/   CI: lint, tests, coverage, security scans
```

## Licence

Code in this repo is MIT licensed, see [LICENSE](LICENSE). The books are
public domain in the USA via Project Gutenberg and are fetched at setup
time, not redistributed here. The MiniLM model is Apache 2.0.
