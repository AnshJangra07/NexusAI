"""Document-level Recall@k, Hit@k and MRR@10 for the NexusAI retriever.

uv run python -m evals.eval_retriever
"""

import argparse
import json
from collections import defaultdict
from statistics import mean

from backend.app.core.config import settings
from evals.config import MANIFEST_PATH, QUESTIONS_PATH, RESULTS_DIR, get_eval_store
from evals.metrics import hit_at_k, recall_at_k, reciprocal_rank, unique_ids

# Chunks fetched per question; enough to yield 10 distinct documents in most cases.
FETCH_CHUNKS = 50


def run() -> dict:
    store = get_eval_store()
    rows = [json.loads(line) for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()]
    # info_not_found has no gold documents; it belongs in the answer (abstention) eval.
    rows = [row for row in rows if row["expected_doc_ids"]]

    details = []
    for row in rows:
        chunks = store.similarity_search(row["question"], k=FETCH_CHUNKS)
        ranked = unique_ids([chunk.metadata["document_id"] for chunk in chunks])
        expected = set(row["expected_doc_ids"])
        details.append(
            {
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "recall@5": recall_at_k(expected, ranked, 5),
                "recall@10": recall_at_k(expected, ranked, 10),
                "hit@5": hit_at_k(expected, ranked, 5),
                "mrr@10": reciprocal_rank(expected, ranked, 10),
                "retrieved": ranked[:10],
                "expected": sorted(expected),
            }
        )

    names = ["recall@5", "recall@10", "hit@5", "mrr@10"]
    overall = {name: round(mean(item[name] for item in details), 4) for name in names}
    by_type = defaultdict(list)
    for item in details:
        by_type[item["question_type"]].append(item)

    report = {
        "config": {
            "vector_store": settings.vector_store_provider,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": store.embedding_provider.model_name,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "fetch_chunks": FETCH_CHUNKS,
            **json.loads(MANIFEST_PATH.read_text(encoding="utf-8")),
        },
        "questions": len(details),
        "metrics": overall,
        "by_type": {
            kind: {"n": len(items), **{n: round(mean(i[n] for i in items), 4) for n in names}}
            for kind, items in sorted(by_type.items())
        },
        "details": details,
    }

    return report


def flat_metrics(report: dict) -> dict:
    """Ids in the form metric_registry.py understands."""
    return {
        f"retriever.{name.replace('@', '_at_')}.avg_score": value
        for name, value in report["metrics"].items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="retriever")
    args = parser.parse_args()

    report = run()
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{args.name}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{report['questions']} questions")
    for name, value in report["metrics"].items():
        print(f"  {name:<10} {value:.3f}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
