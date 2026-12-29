# Design notes

Updated: 29 December 2026

## Goal and constraints

Build a RAG document assistant with a hand-coded agent loop, publish it as
a public GitHub repo with a live demo, and measure how well retrieval,
answering, and refusal work.

Constraints set by the project owner:

- Fully free. No paid APIs, no paid hosting, no API key required.
- Knowledge base from files found online that are public domain or openly
  licensed, safe to reference in a public repo.
- Figures or graphs in the repo showing real measured results.
- Honest measured numbers, including weak points. Only claim what was run.

The project idea is from the @volkan.js AI engineering roadmap
(https://www.instagram.com/p/DgP88EZDGIx/): "Build with RAG + tools, then
code your own agent." The architecture follows the standard RAG pattern
and keeps every moving part visible in plain Python instead of hiding it
inside a framework.

## Corpus choice

Three public domain novels from Project Gutenberg:

| Book | Author | Year | Gutenberg ID | Approx. words |
| --- | --- | --- | --- | --- |
| Alice's Adventures in Wonderland | Lewis Carroll | 1865 | 11 | 26,500 |
| The Time Machine | H. G. Wells | 1895 | 35 | 32,500 |
| Frankenstein | Mary Shelley | 1818 | 84 | 75,000 |

Why these:

- Public domain in the USA, so quoting passages as citations in the demo
  and the evaluation set is safe. Licence detail is in `data/SOURCES.md`.
- Three different authors, styles, and topics, so retrieval has to pick
  the right book as well as the right passage.
- Small enough to index in memory and host on a free tier, large enough
  that chunking and ranking actually matter: 57 chapters, 968 chunks.
- The books are downloaded by a setup script, not committed. This keeps
  the repo small and avoids redistributing Project Gutenberg files with
  their trademark and licence header attached.

## Architecture

```mermaid
flowchart LR
    A[Setup downloads books] --> B[Loader: strip header, split chapters]
    B --> C[Chunker: 180 words, 40 word overlap]
    C --> D[TF-IDF]
    C --> E[Stemmed BM25]
    C --> F[Precomputed MiniLM embeddings]
    Q[User question] --> G[Agent loop, max 5 steps]
    D --> H[Reciprocal rank fusion]
    E --> H
    F --> H
    H --> I[Chapter diversification]
    I --> J[Answerability check]
    J -->|refuse| K[Say it does not know]
    J -->|answer| L[Extractive cited answer]
    L --> M[Optional visitor-key LLM phrasing]
    G --> N[Calculator, summariser, stats tools]
```

### Ingestion and chunking

- Loader reads plain text, removes the Project Gutenberg header and
  footer, normalises whitespace, and splits chapters on per-book heading
  patterns. Frankenstein letters and The Time Machine epilogue are
  handled and covered by tests.
- Chunker: sliding window of 180 words with 40 words of overlap, snapped
  to sentence boundaries where possible. Each chunk keeps book, chapter,
  chunk index, and character offsets, so citations point back to the
  source.
- 180 words is short enough that a retrieved chunk is mostly on-topic,
  long enough to contain a full answer, and inside the 256 word-piece
  input limit of the embedding model.

### Retrieval

Hybrid, equal-weight reciprocal rank fusion (RRF k=60, depth 50) over:

- TF-IDF cosine with scikit-learn, word 1-2 grams, English stop words,
  sublinear term frequency.
- BM25 (k1=1.2, b=0.75) over lightly stemmed content tokens, implemented
  in `src/index.py` with the stemmer in `src/text.py`. Stemming lets
  "capitalists" match "capitalist", which plain BM25 missed.
- Dense embeddings from `sentence-transformers/all-MiniLM-L6-v2`
  (Apache 2.0, 22.7M parameters, 384 dimensions). The quantised ONNX
  model is about 23 MB and downloads to a local cache on first use.
  Chunk embeddings are precomputed offline (`python -m
  src.build_embeddings`) and shipped as `data/embeddings.npz`, about
  0.7 MB of float16 vectors plus chunk ids. The live instance encodes
  only the question, because encoding all 968 chunks took about 100
  seconds locally and does not belong in a free-tier cold start. Stored
  chunk ids must match the current corpus exactly or the dense signal
  disables itself. Model variants are tried widest CPU support first
  (AVX2 quint8, then ARM64, AVX512, AVX512-VNNI, then fp32), each
  proven with a probe encode before it is accepted, and the shipped
  chunk embeddings are built with the AVX2 variant. The tokenizer
  loader supports both tokenizers 0.x and 1.x, because 1.0 removed
  the ``enable_truncation`` API and fresh hosting installs get 1.x.
  The model cache falls back to the system temp directory when the
  home cache is not writable. Any load failure falls back to TF-IDF
  plus BM25 so the demo stays up without Hugging Face, and the reason
  is logged and reported in ``/api/stats`` instead of failing
  silently.
- Chapter diversification after fusion: each already picked chunk from a
  chapter subtracts a small penalty from the next candidate from that
  chapter. Neighbouring chunks otherwise crowd out the answering
  chapter. Measured effect: Hit@5 and MRR rose on both labelled sets.

Equal fusion weights were chosen over a slightly higher-scoring weighted
variant to avoid tuning weights to small labelled sets.

Measured and rejected alternatives:

- Cross-encoder reranker `cross-encoder/ms-marco-MiniLM-L6-v2`,
  quantised ONNX, reranking the top 20 hybrid candidates: worse Hit@1,
  Hit@5, and MRR than fusion on both sets, about 2.8 seconds per query
  locally. Its out-of-corpus scores separated well, but not enough to
  justify the runtime and memory cost on free hosting.
- Model2Vec static embeddings (`potion-base-8M`, `potion-base-32M`):
  weaker in fusion than MiniLM, and the library download was slow and
  unreliable in testing.
- LSA at 100, 200, and 300 components: weaker in fusion than MiniLM.
- Character TF-IDF: strong held-out Hit@1, weaker Hit@5, higher latency.
- PyTorch sentence-transformers in the deployed path: too heavy for free
  hosting memory. It remains in `requirements-optional.txt` for local
  comparison only.

### Answer generation and abstention

Default: extractive. The composer picks the best sentences from the top
chunks, scored by stemmed IDF-weighted query overlap, and attaches a
citation to each one.

Before answering, `src/answerability.py` estimates whether the books can
answer the question. A single score threshold failed before: TF-IDF
cosine distributions for answerable and unanswerable questions overlapped
so much that refusing all 8 original out-of-corpus questions would also
refuse about 37% of answerable ones. The replacement is a regularised
logistic model over evidence features:

- TF-IDF top score and gap to second place.
- IDF-weighted query-term coverage in the top chunk and top three.
- Out-of-vocabulary mass: query terms the corpus has never seen.
- Absent capitalised entities.
- Normalised BM25 strength and gap.
- Agreement between fused and BM25 top results.
- Average query-term IDF.
- Dense top similarity, the strongest single feature.

A number or year absent from the corpus is refused directly. Empty and
stop-word-only questions are refused. Weights, feature means, and scales
were trained offline on the original 38-question set with class-balanced
regularised logistic regression and are stored as constants, so there is
no training at runtime and the rule stays inspectable. Refusal threshold
is 0.35 probability.

Result with the AVX2 dense variant: 7 of 8 original and 11 of 12
held-out far out-of-corpus questions refused, with no false refusals
on either set. Retraining the weights on the 38-question set with the
new dense feature was measured and rejected: it overfitted and made
held-out refusal worse, so the original weights stay. Near-miss
questions, where the entity is in the books but the asked fact is absent
(Alice's surname, the creature's name, Weena's eye colour), are mostly
not refused: 1 of 8. That is the main remaining abstention weakness and
is stated in the README rather than tuned away on 8 questions.

Optional LLM phrasing: `src/llm.py` accepts a visitor-supplied Groq key
for one request and asks `openai/gpt-oss-20b` to answer from the top five
retrieved passages only, with a citation marker after every claim. One
uncached question costs one model call. Answers are cached in memory by
question plus chunk ids, never by key. Empty replies, "passages do not
answer" replies, uncited replies, and invented citation numbers are
rejected. No key, an abstention, a model failure, or a rejected reply all
fall back to the extractive answer. The model never overrides an
abstention. No owner key is stored in the repo or hosting environment.
Live checks on 29 December 2026 used 4 model calls: one cited Alice
answer accepted, one creature question correctly refused by the model
when retrieval gave it the wrong chapters, then answered from Chapter 10
after diversification, and one out-of-corpus question refused before any
model call.

### Agent loop and tools

Hand-coded loop, no agent framework:

- State: the question, a list of steps taken, tool results so far.
- Each step, a transparent rule-based planner decides the next action:
  arithmetic routes to the calculator, "summarise" routes to the
  summariser, everything else searches first. When answerability is
  below 0.65 but still answerable, one context expansion runs before
  answering.
- Tools: `search_documents(query, k)`, `expand_context(chunk_id)`,
  `summarise_document(book, chapter)`, `calculator(expression)` using a
  safe AST evaluator (no `eval`), and `corpus_stats()`.
- Hard cap of 5 steps, every step logged (tool, arguments, reason,
  result summary, latency) and shown in the UI.
- In agent mode the optional LLM layer only rephrases pure search
  answers. Compound answers involving the calculator or summariser are
  never overwritten by the model.

### Evaluation and figures

As built in `src/evaluate.py` (run `python -m src.evaluate`):

- Original set: 38 questions in `eval/questions.json`, 30 in-corpus with
  evidence chapters, 8 out-of-corpus.
- Held-out set: 42 questions in `eval/heldout_questions.json`, 30
  in-corpus, 12 out-of-corpus. Written before the new stack was tuned
  and not used to train the answerability model. Candidate stacks were
  compared on both sets, so it is reported as a generalisation check,
  not a fully untouched test set.
- Near-miss set: 8 unanswerable questions in
  `eval/near_miss_questions.json`, reported separately, not tuned
  against.
- Metrics: Hit@1/3/5/10 at chapter level, MRR, top-1 book accuracy,
  Hit@5 Wilson 95% intervals, per-book breakdowns, hard questions with
  rank missing or worse than 5, expected-term recall, citation rate,
  abstention rates, refusal threshold sweep, and latency with the signal
  cache cleared so dense question encoding is included.
- Charts in `docs/figures/`: Hit@k overall and per book, answerability
  probability distributions, and the refusal threshold trade-off.
  Per-question detail is in `eval/results.json`.
- Headline measured results, 29 December 2026, after the dense model
  moved to the AVX2 variant: original Hit@5 93.3%, MRR 0.811,
  out-of-corpus refusal 7/8. Held-out Hit@5 86.7%, MRR 0.717, refusal
  11/12. Near-miss refusal 1/8. Median latency about 22 ms, up from
  about 3.5 ms for TF-IDF only. Full tables are in the README.

### Web UI, API, and hosting

- FastAPI backend in `src/web.py` with `GET /`, `GET /api/health`,
  `GET /api/stats`, and `POST /api/ask`, plus one static page in
  `static/index.html` with no build step and no external assets. The UI
  shows the answer, answer mode, answerability, citations, retrieved
  passages with per-signal scores, the agent step log, and an optional
  visitor Groq key field.
- The engine is built lazily on the first request that needs it, so the
  health check answers before the index exists. Questions are capped at
  500 characters, `k` at 10, and the visitor key field at 200 characters.
- Hosting: Render free web service, described by `render.yaml`, live at
  https://rag-document-assistant-uyuv.onrender.com. It sleeps when idle,
  so the first load after a quiet spell can take up to a minute.
- Memory check for the dense path: a query-only process with the model
  and embeddings loaded measured about 109 MB RSS locally. Corpus
  embeddings are precomputed, so the instance never encodes the corpus.

### Quality checks

GitHub Actions, free for this public repo, defined in
`.github/workflows/ci.yml`:

- Ruff lint on `src/` and `tests/`, with security rules enabled.
  Hardcoded HTTPS download URLs carry justified ignores.
- 61 tests on Python 3.10 and 3.12, including Hypothesis property tests
  for score and probability bounds, with a 70% coverage gate. Measured
  coverage was 77%.
- Bandit scan at medium severity and above, plus pip-audit on runtime
  dependencies.
- Least-privilege workflow permissions, concurrency cancellation, job
  timeouts, and Dependabot for pip and GitHub Actions.

## Repo layout

```text
rag-document-assistant/
  README.md
  LICENSE
  requirements.txt           runtime deps
  requirements-dev.txt       tests, evaluation, lint, security tools
  requirements-optional.txt  PyTorch dense path, local comparison only
  pyproject.toml             Ruff and pytest configuration
  render.yaml                free Render web service blueprint
  .github/workflows/ci.yml   lint, tests, coverage, security checks
  .github/dependabot.yml     dependency update checks
  data/
    SOURCES.md               corpus sources and licences
    embeddings.npz           precomputed MiniLM chunk embeddings
    raw/                     downloaded books (gitignored)
  docs/
    design.md                this file
    figures/                 evaluation charts used in the README
  src/
    loader.py                download, clean, chapter split
    chunker.py               180-word chunks, 40-word overlap
    text.py                  tokenisation and light stemmer
    index.py                 TF-IDF, BM25, ONNX MiniLM, RRF fusion
    answerability.py         evidence features and refusal probability
    answer.py                extractive composer with citations
    llm.py                   optional visitor-key Groq phrasing
    build_embeddings.py      regenerate data/embeddings.npz
    engine.py                corpus to chunks to index to cited answer
    tools.py                 search, expand, summariser, calculator, stats
    agent.py                 hand-coded loop, planner, step logging
    cli.py                   command line interface
    evaluate.py              labelled evaluation, metrics, figures
    web.py                   FastAPI web UI and JSON API
  static/index.html          single-page web UI
  eval/                      labelled sets and measured results
  tests/                     61 tests
```

## Risks and known limits

- Near-miss abstention: 1 of 8 refused. Entity-present but fact-absent
  questions still get topical cited passages. Far out-of-corpus refusal
  mostly works on the measured sets (7/8 and 11/12), near-miss refusal
  does not yet.
- Small labelled sets: Wilson intervals are wide, and chapter-level
  labels reward the right chapter rather than the exact sentence.
- Extractive answers read less fluently than LLM answers and some are
  partial. The optional LLM layer improves phrasing but can fluently
  phrase a wrong-chapter retrieval. Citation checks verify markers, not
  claim support.
- Latency trade-off: median query time rose from about 3.5 ms to about
  100 ms for dense question encoding. Still fast for a demo, not free.
- Free hosting cold starts: the demo is slow on first load after idle,
  and the first engine build downloads books and the embedding model.
  Dense failure falls back to lexical retrieval instead of breaking.
- Chapter detection differs per book. Per-book heading patterns are
  covered by tests: 57 chapters detected in total.
