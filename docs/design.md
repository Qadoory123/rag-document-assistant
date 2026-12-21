# Design notes

Date: 21 December 2026

## Goal and constraints

Build a RAG document assistant with a hand-coded agent loop, publish it as a
public GitHub repo with a live demo, and measure how well retrieval works.

Constraints set by the project owner:

- Fully free and local. No paid APIs, no paid hosting, no API key required.
- Knowledge base from files found online that are public domain or openly
  licensed, safe to reference in a public repo.
- Figures or graphs in the repo showing real measured results.

The project idea is from the @volkan.js AI engineering roadmap
(https://www.instagram.com/p/DgP88EZDGIx/): "Build with RAG + tools, then code
your own agent." The reel's linked video was not needed for this design; the
architecture below follows the standard RAG pattern and keeps every moving
part visible in plain Python instead of hiding it inside a framework.

## Corpus choice

Three public domain novels from Project Gutenberg:

| Book | Author | Year | Gutenberg ID | Approx. words |
| --- | --- | --- | --- | --- |
| Alice's Adventures in Wonderland | Lewis Carroll | 1865 | 11 | 26,500 |
| The Time Machine | H. G. Wells | 1895 | 35 | 32,500 |
| Frankenstein | Mary Shelley | 1818 | 84 | 75,000 |

Why these:

- Public domain in the USA, so quoting passages as citations in the demo and
  the evaluation set is safe. Licence detail is in `data/SOURCES.md`.
- Three different authors, styles, and topics (fantasy, science fiction,
  gothic horror), so retrieval has to pick the right book as well as the right
  passage. That makes the evaluation more meaningful than a single book.
- Total size is about 134,000 words, small enough to index in memory in
  seconds and to host on a free tier, large enough that chunking and ranking
  actually matter.
- The books are downloaded by a setup script, not committed. This keeps the
  repo small and avoids redistributing Project Gutenberg files with their
  trademark and licence header attached.

## Architecture

```mermaid
flowchart LR
    A[Setup script downloads books] --> B[Loader: strip Gutenberg header/footer, split chapters]
    B --> C[Chunker: 180 words, 40 word overlap]
    C --> D[TF-IDF index, word 1-2 grams]
    Q[User question] --> E[Agent loop, max 5 steps]
    E -->|search_documents| D
    E -->|summarise_document| F[Extractive summariser]
    E -->|calculator| G[Safe AST calculator]
    D --> H[Top-k chunks with scores]
    H --> I[Extractive answer composer]
    I --> J[Answer plus citations]
    E --> J
```

### Ingestion and chunking

- Loader reads plain text, removes the Project Gutenberg header and footer
  (everything outside the `*** START OF ... ***` and `*** END OF ... ***`
  markers), normalises whitespace, and splits chapters on chapter headings
  where they exist.
- Chunker: sliding window of 180 words with 40 words of overlap, snapped to
  sentence boundaries where possible. Each chunk keeps metadata: book, chapter,
  chunk index, and character offsets, so citations can point back to the source.
- 180 words is a deliberate middle ground: short enough that a retrieved chunk
  is mostly on-topic, long enough to contain a full answer. It also fits
  inside the 256 word-piece input limit of the optional embedding model below.

### Retrieval

Default: TF-IDF with scikit-learn (`TfidfVectorizer`, word n-grams 1 to 2,
English stop words removed, sublinear term frequency), cosine similarity,
top-k returned with scores.

Why TF-IDF first:

- Zero cost, no model download, runs in milliseconds on CPU, and the whole
  index fits easily in a free hosting tier's memory.
- It is a strong baseline for keyword-heavy questions over named characters
  and places, which is most of what people ask about novels.
- It gives the evaluation stage an honest baseline to measure against.

Optional dense retrieval: `sentence-transformers/all-MiniLM-L6-v2` is Apache
2.0 licensed, about 22.7M parameters, 384-dimension embeddings, roughly 90 MB
on disk, and runs on CPU. It is kept optional because it pulls in PyTorch,
which is heavy for free hosting. If it is installed, the engine can use it
alone or fuse its ranking with TF-IDF using reciprocal rank fusion. The
the planned evaluation decides whether it earns its place; it is not assumed.

A hand-coded BM25 ranker is also planned as a second baseline for evaluation,
since it needs no extra dependencies and makes the comparison chart more
interesting (TF-IDF vs BM25, and dense if available).

### Answer generation

Default: extractive. The composer picks the best sentences from the top
chunks, stitches them into a short answer, and attaches a citation to every
claim (book, chapter, chunk id). If the best retrieval score is below a
threshold, it says it does not know instead of guessing. This abstention
behaviour will be tested in evaluation with out-of-corpus questions.

Optional LLM hook: a small `Generator` interface with the extractive composer
as the default implementation. A local model (for example via Ollama) or any
OpenAI-compatible endpoint can be dropped in through environment variables,
but nothing in the default path needs a key or a network call.

### Agent loop and tools

Hand-coded loop, no agent framework:

- State: the question, a list of steps taken, tool results so far.
- Each step, a planner decides the next action: call a tool or finish.
  The default planner is rule-based and transparent (for example, a question
  containing an arithmetic expression routes to the calculator; "summarise"
  routes to the summariser; everything else searches first, then optionally
  expands context around the best chunk before answering). An LLM planner can
  implement the same interface later.
- Tools: `search_documents(query, k)`, `expand_context(chunk_id)`,
  `summarise_document(book, chapter)`, `calculator(expression)` using a safe
  AST evaluator (no `eval`), and `corpus_stats()`.
- Hard cap of 5 steps, every step logged (tool, arguments, result summary,
  latency) and shown in the UI, so a reader can see exactly what the agent did.

### Evaluation and figures

- Labelled set of 30 questions, 10 per book, each with the chapter that
  contains the answer, plus 5 out-of-corpus questions that should trigger
  abstention.
- Metrics: recall@1, recall@3, recall@5, mean reciprocal rank, median query
  latency, and abstention accuracy on the out-of-corpus set.
- Charts saved as PNGs for the README: recall@k by method (TF-IDF vs BM25,
  plus dense if run), latency comparison, and chunk count per book.
- Only measured numbers go in the README. If a method is not run, it is not
  claimed.

### Web UI, API, and hosting

- FastAPI backend with `/ask`, `/search`, and `/stats` endpoints, plus a
  single static HTML/CSS/JS page (no build step) showing the answer,
  citations, and the agent step log.
- Hosting: Render free web service is the first choice. It runs a plain
  Python service for free and sleeps after about 15 minutes idle, which is
  acceptable for a portfolio demo if the README says the first load can take
  about a minute. Hugging Face Spaces was considered, but as of late 2026
  creating a Gradio or Docker Space on free CPU hardware needs a paid PRO
  plan, so it no longer fits the fully free constraint. This gets rechecked
  before deploying.
- Keeping the default stack to FastAPI plus scikit-learn (no PyTorch) is what
  makes the free tier viable, which is another reason dense embeddings stay
  optional.

## Repo layout (planned)

```text
rag-document-assistant/
  README.md
  LICENSE
  requirements.txt
  data/
    SOURCES.md          corpus sources and licences
    raw/                downloaded books (gitignored)
  docs/
    design.md           this file
  src/
    loader.py           download, clean, chapter split
    chunker.py
    index.py            TF-IDF (and optional dense) index
    answer.py           extractive composer, Generator interface
    agent.py            hand-coded loop and planner
    tools.py
    api.py              FastAPI app
  eval/
    questions.json      labelled evaluation set
    run_eval.py
    figures/            generated charts
  web/
    index.html
  tests/
```

## Risks and open questions

- Free hosting cold starts: the demo will be slow on first load after idle.
  Mitigation: keep dependencies light, build the index at startup from the
  downloaded texts (fast at this corpus size), and state the cold start in
  the README.
- Extractive answers read less fluently than LLM answers. That is the honest
  trade for zero cost and full citation grounding; the Generator interface
  leaves the upgrade path open.
- Chapter detection differs per book (Frankenstein uses letters plus
  chapters). The loader needs per-book heading patterns, verified in the loader
  by printing chapter counts per book.
