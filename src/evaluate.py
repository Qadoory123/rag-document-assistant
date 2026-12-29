"""Evaluation over hand-labelled question sets.

Three sets are measured: the original questions (also used to train
the answerability weights), a held-out set written afterwards and
never used for training or threshold choice, and near-miss questions
whose entity is in the books but whose asked fact is not. Measures
chapter-level retrieval quality (hit@k with Wilson confidence
intervals, MRR, per-book and hard-question breakdowns), extractive
answer checks, abstention on each set, and query latency. Writes a
JSON report and three figures for the README.

Run it with:

    python -m src.evaluate

The labelled set lives in ``eval/questions.json``. Figures need
matplotlib, which is in ``requirements-dev.txt`` only, so the default
runtime stays a single dependency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from .answerability import REFUSE_BELOW
from .engine import RagEngine

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = ROOT / "eval" / "questions.json"
HELDOUT_QUESTIONS = ROOT / "eval" / "heldout_questions.json"
NEAR_MISS_QUESTIONS = ROOT / "eval" / "near_miss_questions.json"
DEFAULT_RESULTS = ROOT / "eval" / "results.json"
DEFAULT_FIGURES = ROOT / "docs" / "figures"
K_VALUES = (1, 3, 5, 10)


def load_questions(path: Path = DEFAULT_QUESTIONS) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data["questions"]
    for item in questions:
        if not item.get("question"):
            raise ValueError(f"question entry missing text: {item!r}")
        if item.get("book") and not item.get("chapters"):
            raise ValueError(f"in-corpus question needs chapters: {item['id']}")
    return questions


def first_relevant_rank(results, book: str, chapters: list[str]) -> int | None:
    """1-based rank of the first chunk from an expected chapter, if any."""
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        if chunk.book_title == book and chunk.chapter_label in chapters:
            return rank
    return None


def summarise(rows: list[dict]) -> dict:
    """Aggregate per-question rows into headline metrics."""
    in_corpus = [r for r in rows if r["book"]]
    out_corpus = [r for r in rows if not r["book"]]

    def rate(items, predicate):
        return round(sum(1 for i in items if predicate(i)) / len(items), 4) if items else None

    summary = {
        "questions": len(rows),
        "in_corpus": len(in_corpus),
        "out_of_corpus": len(out_corpus),
        "hit_at_k": {
            str(k): rate(in_corpus, lambda r, k=k: r["rank"] is not None and r["rank"] <= k)
            for k in K_VALUES
        },
        "mrr": round(
            sum(1 / r["rank"] if r["rank"] else 0.0 for r in in_corpus) / len(in_corpus), 4
        ) if in_corpus else None,
        "top1_book_accuracy": rate(in_corpus, lambda r: r["top1_book"] == r["book"]),
        "in_corpus_abstention_rate": rate(in_corpus, lambda r: r["abstained"]),
        "out_of_corpus_abstention_rate": rate(out_corpus, lambda r: r["abstained"]),
        "answers_with_citation_rate": rate(
            [r for r in in_corpus if not r["abstained"]], lambda r: bool(r["citations"])
        ),
        "expected_term_recall": round(
            statistics.mean(
                r["term_recall"] for r in in_corpus if r["term_recall"] is not None
            ),
            4,
        )
        if any(r["term_recall"] is not None for r in in_corpus)
        else None,
        "latency_ms": {
            "median": round(statistics.median(r["latency_ms"] for r in rows), 2),
            "p95": round(sorted(r["latency_ms"] for r in rows)[int(0.95 * (len(rows) - 1))], 2),
            "max": round(max(r["latency_ms"] for r in rows), 2),
        },
        "best_score": {
            "in_corpus_median": round(
                statistics.median(r["best_score"] for r in in_corpus), 4
            )
            if in_corpus
            else None,
            "in_corpus_min": round(min(r["best_score"] for r in in_corpus), 4)
            if in_corpus
            else None,
            "out_of_corpus_median": round(
                statistics.median(r["best_score"] for r in out_corpus), 4
            )
            if out_corpus
            else None,
            "out_of_corpus_max": round(max(r["best_score"] for r in out_corpus), 4)
            if out_corpus
            else None,
        },
        "refuse_below_probability": REFUSE_BELOW,
    }
    def wilson(successes: int, total: int) -> list[float] | None:
        if not total:
            return None
        z = 1.96
        p = successes / total
        denom = 1 + z * z / total
        centre = (p + z * z / (2 * total)) / denom
        margin = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5 / denom
        return [round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)]

    hit5 = sum(1 for r in in_corpus if r["rank"] is not None and r["rank"] <= 5)
    summary["hit_at_5_wilson95"] = wilson(hit5, len(in_corpus))
    summary["hard_questions"] = [
        {"id": r["id"], "rank": r["rank"], "question": r["question"]}
        for r in in_corpus
        if r["rank"] is None or r["rank"] > 5
    ]
    by_book = {}
    for book in sorted({r["book"] for r in in_corpus}):
        items = [r for r in in_corpus if r["book"] == book]
        by_book[book] = {
            "questions": len(items),
            "hit_at_k": {
                str(k): rate(items, lambda r, k=k: r["rank"] is not None and r["rank"] <= k)
                for k in K_VALUES
            },
            "mrr": round(sum(1 / r["rank"] if r["rank"] else 0.0 for r in items) / len(items), 4),
        }
    summary["by_book"] = by_book
    return summary


def threshold_sweep(rows: list[dict]) -> list[dict]:
    """Answerability-probability abstention trade-off."""
    in_corpus = [r for r in rows if r["book"]]
    out_corpus = [r for r in rows if not r["book"]]
    sweep = []
    for step in range(0, 31):
        threshold = step / 100
        sweep.append(
            {
                "threshold": threshold,
                "in_corpus_answered_rate": round(
                    sum(1 for r in in_corpus if (r.get("answerability") or 0) >= threshold)
                    / len(in_corpus),
                    4,
                )
                if in_corpus
                else None,
                "out_of_corpus_abstention_rate": round(
                    sum(1 for r in out_corpus if (r.get("answerability") or 0) < threshold)
                    / len(out_corpus),
                    4,
                )
                if out_corpus
                else None,
            }
        )
    return sweep


def run_evaluation(engine: RagEngine, questions: list[dict]) -> dict:
    rows = []
    for item in questions:
        results = engine.search(item["question"], k=max(K_VALUES))
        rank = (
            first_relevant_rank(results, item["book"], item["chapters"])
            if item["book"]
            else None
        )
        # Clear the per-question signal cache so latency includes the
        # dense question encoding, as a fresh visitor request would.
        engine.index._signal_cache.clear()
        asked = engine.ask(item["question"], k=5)
        answer_lower = asked.answer.text.lower()
        terms = [t.lower() for t in item.get("expected_terms", [])]
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "book": item["book"],
                "expected_chapters": item["chapters"],
                "rank": rank,
                "top1_book": results[0].chunk.book_title if results else None,
                "top1": results[0].chunk.citation if results else None,
                "best_score": round(results[0].score, 4) if results else 0.0,
                "abstained": asked.answer.abstained,
                "answerability": (
                    round(asked.answer.answerability, 4)
                    if asked.answer.answerability is not None
                    else None
                ),
                "citations": asked.answer.citations,
                "term_recall": round(
                    sum(1 for t in terms if t in answer_lower) / len(terms), 4
                ) if terms else None,
                "latency_ms": round(asked.latency_ms, 2),
                "answer": asked.answer.text,
            }
        )
    return {
        "summary": summarise(rows),
        "threshold_sweep": threshold_sweep(rows),
        "questions": rows,
    }


def make_figures(report: dict, figures_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = report["summary"]
    rows = report["questions"]
    paths = []

    # 1. Hit@k overall and per book.
    fig, ax = plt.subplots(figsize=(7, 4))
    ks = [str(k) for k in K_VALUES]
    ax.plot(ks, [summary["hit_at_k"][k] for k in ks], marker="o", linewidth=2, label="All books")
    for book, stats in summary["by_book"].items():
        short_names = {
            "Alice's Adventures in Wonderland": "Alice",
            "The Time Machine": "Time Machine",
        }
        short = short_names.get(book, book)
        ax.plot(ks, [stats["hit_at_k"][k] for k in ks], marker="s", linestyle="--", label=short)
    ax.set_xlabel("k (chunks retrieved)")
    ax.set_ylabel("Hit rate (expected chapter in top k)")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Chapter-level retrieval hit rate ({summary['in_corpus']} labelled questions)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = figures_dir / "retrieval-hit-at-k.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    # 2. Best-score distribution, in-corpus against out-of-corpus.
    fig, ax = plt.subplots(figsize=(7, 4))
    for y, (_label, items) in enumerate(
        [
            ("Out of corpus", [r for r in rows if not r["book"]]),
            ("In corpus", [r for r in rows if r["book"]]),
        ]
    ):
        scores = [r.get("answerability") or 0 for r in items]
        ax.scatter(scores, [y] * len(scores), s=55, alpha=0.75)
    ax.axvline(
        REFUSE_BELOW, color="crimson", linestyle="--",
        label=f"Refuse below ({REFUSE_BELOW})",
    )
    ax.set_yticks([0, 1], ["Out of corpus", "In corpus"])
    ax.set_xlabel("Answerability probability")
    ax.set_title("Answerability: answerable against unanswerable questions")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = figures_dir / "score-distribution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    # 3. Threshold sweep trade-off.
    sweep = report["threshold_sweep"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        [s["threshold"] for s in sweep],
        [s["in_corpus_answered_rate"] for s in sweep],
        marker="o",
        label="In-corpus questions answered",
    )
    ax.plot(
        [s["threshold"] for s in sweep],
        [s["out_of_corpus_abstention_rate"] for s in sweep],
        marker="s",
        label="Out-of-corpus questions refused",
    )
    ax.axvline(
        REFUSE_BELOW, color="crimson", linestyle="--",
        label=f"Current threshold ({REFUSE_BELOW})",
    )
    ax.set_xlabel("Refusal threshold on answerability probability")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Abstention threshold trade-off")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = figures_dir / "threshold-sweep.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the labelled evaluation set.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    engine = RagEngine.from_data_dir()
    build_seconds = time.perf_counter() - started
    report = run_evaluation(engine, load_questions(args.questions))
    report["heldout"] = run_evaluation(engine, load_questions(HELDOUT_QUESTIONS))
    report["near_miss"] = run_evaluation(
        engine, load_questions(NEAR_MISS_QUESTIONS)
    )
    report["corpus"] = engine.stats()
    report["index_build_seconds"] = round(build_seconds, 2)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    print(f"Questions: {s['questions']} ({s['in_corpus']} in corpus, {s['out_of_corpus']} out)")
    print("Hit@k:", ", ".join(f"@{k}={v:.1%}" for k, v in s["hit_at_k"].items()))
    print(f"MRR: {s['mrr']:.3f}  Top-1 book accuracy: {s['top1_book_accuracy']:.1%}")
    print(f"Expected-term recall in answers: {s['expected_term_recall']:.1%}")
    print(
        f"Abstention: in corpus {s['in_corpus_abstention_rate']:.1%}, "
        f"out of corpus {s['out_of_corpus_abstention_rate']:.1%} "
        f"(refuse below {s['refuse_below_probability']})"
    )
    print(f"Latency median {s['latency_ms']['median']} ms, p95 {s['latency_ms']['p95']} ms")
    for label in ("heldout", "near_miss"):
        hs = report[label]["summary"]
        print(
            f"{label}: Hit@5 {hs['hit_at_k']['5']}, MRR {hs['mrr']}, "
            f"in-corpus abstention {hs['in_corpus_abstention_rate']}, "
            f"out-of-corpus abstention {hs['out_of_corpus_abstention_rate']}"
        )
    print(f"Index build: {build_seconds:.1f} s; results written to {args.results}")
    if not args.no_figures:
        for path in make_figures(report, args.figures):
            print(f"Figure: {path}")


if __name__ == "__main__":
    main()
