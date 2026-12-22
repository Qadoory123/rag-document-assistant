# RAG Document Assistant

A retrieval-augmented generation (RAG) document assistant with a hand-coded
agent loop. It answers questions over a small set of public domain books,
shows the passages it used as citations, and can call simple tools such as a
calculator and a document summariser.

Everything runs locally and for free. There is no paid API key: retrieval is
TF-IDF by default, answers are composed extractively from retrieved passages,
and an optional local embedding model or LLM can be plugged in later through
a small interface.

**Status: in progress, core engine and agent loop working.** From the
command line it downloads the books, chunks them, builds a TF-IDF index,
answers questions with cited passages, and runs a hand-coded agent loop
that routes requests to tools and logs every step. Measured evaluation
and a web demo are still to come. Design notes are in
[docs/design.md](docs/design.md).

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

```bash
pip install -r requirements.txt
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

## What works so far (measured)

Measured on 21 and 22 December 2026 over the real downloaded corpus:

| Measure | Result |
| --- | --- |
| Chapters detected | 57 (Alice 12, The Time Machine 17 incl. Epilogue, Frankenstein 28 incl. 4 letters) |
| Chunks (180 words, 40 overlap) | 968 (Alice 191, The Time Machine 234, Frankenstein 543) |
| TF-IDF vocabulary (1-2 grams) | 60,109 terms |
| Index build (load, chunk, TF-IDF) | about 3.4 s |
| Query latency, median of 7 sample questions | 5.5 ms |
| Tests | 41 passed (`python -m pytest tests -q`, needs `requirements-dev.txt`) |

Sample questions were run across all three books. Retrieval put the right
book and chapter at the top for the Alice and creature questions above.
Known limits, honestly: extractive answers quote sentences rather than
paraphrasing, so some answers are partial. "Who are the Morlocks and
where do they live?" retrieves action scenes instead of the explanation
chapter, "How does Victor Frankenstein bring his creature to life?" gets
weak passages because the novel itself never explains the method, and an
out-of-corpus question ("What is the capital of France?") still returns
Alice's "London is the capital of Paris" joke instead of abstaining, and
whole-book summaries are extractive sentence picks, so they read as
highlights rather than a fluent synopsis.
The evaluation stage will measure recall, MRR and abstention properly with
a labelled question set instead of relying on samples.

## Architecture

```mermaid
flowchart LR
    A[Public domain books] --> B[Loader and chunker]
    B --> C[TF-IDF index]
    Q[User question] --> D[Agent loop]
    D -->|search_documents| C
    D -->|summarise| E[Extractive summariser]
    D -->|calculator| F[Safe calculator]
    C --> G[Retrieved chunks]
    G --> H[Answer with citations]
    D --> H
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
tests/         loader, chunker, engine, tools and agent tests (no network needed)
data/SOURCES.md  corpus sources and licences
docs/design.md   architecture and design notes
```

## Licence

Code in this repo is MIT licensed, see [LICENSE](LICENSE). The books are
public domain in the USA via Project Gutenberg and are fetched at setup time,
not redistributed here.
