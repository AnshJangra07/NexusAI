"""Measure dense ANN neighbor overlap with exact server search; not task Recall@K."""
import argparse
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter

from qdrant_client import models

from backend.app.core.config import settings
from backend.app.vectorstores.hybrid_schema import DENSE_VECTOR
from evals.config import build_read_only_retrieval_service
from evals.corpus import active_corpus
from evals.dataset import load_retrieval_dataset


def latency(values):
    return {
        "mean_ms": mean(values), "median_ms": median(values),
        "p95_ms": sorted(values)[ceil(0.95 * len(values)) - 1],
    }


def query_dense(store, vector, *, k, ef, exact):
    started = perf_counter()
    response = store._client.query_points(
        collection_name=store.collection_name, query=vector, using=DENSE_VECTOR,
        query_filter=store._build_search_filter(),
        search_params=models.SearchParams(hnsw_ef=ef, exact=exact), limit=k,
        with_payload=False, with_vectors=False,
    )
    elapsed = (perf_counter() - started) * 1000
    ids = {str(point.id) for point in response.points}
    if len(ids) != k:
        raise RuntimeError(f"Expected {k} unique scoped candidates; got {len(ids)}.")
    return ids, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--efs", nargs="+", type=int, default=[64, 128, 256])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.limit < 1 or not 1 <= args.k <= 50
            or len(set(args.efs)) != len(args.efs)
            or any(not args.k <= ef <= 4096 for ef in args.efs)):
        parser.error("Invalid limit, k or ef values (ef must be >= k).")
    if args.output.exists():
        raise FileExistsError(args.output)
    corpus = active_corpus()
    if corpus is None or not settings.qdrant_url:
        raise RuntimeError("Select the multisource manifest and Qdrant server first.")

    store = build_read_only_retrieval_service().vector_store
    info = store._client.get_collection(store.collection_name)
    if info.status != models.CollectionStatus.GREEN or not info.indexed_vectors_count:
        raise RuntimeError("Wait for Qdrant indexing before benchmarking.")
    questions = load_retrieval_dataset()
    if args.limit >= len(questions):
        parser.error("Reserve at least one question for warm-up.")
    sample = Random(args.seed).sample(questions, args.limit + 1)  # noqa: S311
    records = []
    for i, question in enumerate(sample):
        # Embed each query only once. Every search uses exactly the same query vector.
        vector = store.embedding_provider.embed_query(question.question)
        ef_values = args.efs if i % 2 == 0 else list(reversed(args.efs))
        runs = {}
        # Alternate exact-first vs exact-last to reduce order/warm-cache bias.
        order = [None, *ef_values] if i % 2 == 0 else [*ef_values, None]
        for ef in order:
            runs[ef] = query_dense(
                store, vector, k=args.k, ef=ef or args.k, exact=ef is None,
            )
        if i == 0:
            continue  # warm-up, not part of the measured sample
        exact_ids, exact_ms = runs[None]
        row = {
            "question_id": question.question_id, "exact_ms": exact_ms,
            "ann": {
                str(ef): {
                    "neighbor_recall": len(runs[ef][0] & exact_ids) / args.k,
                    "latency_ms": runs[ef][1],
                }
                for ef in args.efs
            },
        }
        records.append(row)
        print(f"[{i}/{args.limit}] {question.question_id}", flush=True)
    summary = {}
    for ef in args.efs:
        key = str(ef)
        rows = [row["ann"][key] for row in records]
        summary[key] = {
            "mean_neighbor_recall": mean(row["neighbor_recall"] for row in rows),
            **latency([row["latency_ms"] for row in rows]),
        }
    report = {
        "metric": "dense_ann_neighbor_overlap_vs_exact", "k": args.k,
        "questions": len(records), "seed": args.seed,
        "dataset_sha256": corpus["dataset_sha256"], "collection": store.collection_name,
        "indexed_vectors_count": info.indexed_vectors_count,
        "hnsw_config": info.config.hnsw_config.model_dump(mode="json"),
        "exact": latency([row["exact_ms"] for row in records]),
        "ann": summary, "results": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"exact": report["exact"], "ann": summary}, indent=2))
    print("Dense vector-search client time only; excludes embedding, BM25 and reranking.")
    print("Report:", args.output)


if __name__ == "__main__":
    main()
