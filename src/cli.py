"""Command line entry point.

Examples:
    python -m src.cli "Why does Alice follow the White Rabbit?"
    python -m src.cli --stats
    python -m src.cli --top-k 3 "Who are the Morlocks?"
    python -m src.cli --agent "Summarise Frankenstein chapter 5"
    python -m src.cli --agent "What is 968 / 3?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import Agent
from .engine import DEFAULT_DATA_DIR, RagEngine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask questions over Alice's Adventures in Wonderland, "
        "The Time Machine and Frankenstein. Runs locally, no API key."
    )
    parser.add_argument("question", nargs="*", help="the question to ask")
    parser.add_argument("--top-k", type=int, default=5, help="chunks to retrieve")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="folder holding the downloaded books (default: data/raw)",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="fail instead of downloading missing books",
    )
    parser.add_argument(
        "--stats", action="store_true", help="print corpus and index stats, then exit"
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help="run the hand-coded agent loop and print its step log",
    )
    args = parser.parse_args(argv)

    try:
        engine = RagEngine.from_data_dir(
            args.data_dir, download=not args.no_download
        )
    except FileNotFoundError as error:
        print(f"Missing book file: {error.filename}", file=sys.stderr)
        print("Run without --no-download to fetch the corpus.", file=sys.stderr)
        return 1

    if args.stats:
        stats = engine.stats()
        print(f"Books: {stats['books']}")
        print(f"Chapters: {stats['chapters']}")
        print(f"Chunks: {stats['chunks']}")
        for book, count in stats["chunks_per_book"].items():
            print(f"  {book}: {count} chunks")
        print(f"Vocabulary (1-2 grams): {stats['vocabulary_size']:,}")
        print(f"Words across chunks (with overlap): {stats['total_words']:,}")
        print(f"Dense MiniLM retrieval: {stats['dense_retrieval']}")
        return 0

    question = " ".join(args.question).strip()
    if not question:
        parser.print_usage(sys.stderr)
        print("Give a question, or use --stats.", file=sys.stderr)
        return 2

    if args.agent:
        agent_result = Agent(engine).run(question)
        print(agent_result.answer)
        print()
        print(f"Agent steps ({agent_result.latency_ms:.1f} ms total):")
        print(agent_result.format_log())
        return 0

    result = engine.ask(question, k=args.top_k)
    print(result.answer.text)
    print()
    print(f"Retrieved {len(result.sources)} chunks in {result.latency_ms:.1f} ms:")
    for source in result.sources:
        print(f"  {source.score:.3f}  {source.chunk.citation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
