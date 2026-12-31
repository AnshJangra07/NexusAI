import argparse
import asyncio
import json
import random
from pathlib import Path
from time import perf_counter

from backend.app.agents.query_refiner import QueryRefiner
from backend.app.core.config import settings
from backend.app.core.exceptions import AppError
from backend.app.llms.factory import get_llm_provider

from evals.config import build_read_only_retrieval_service
from evals.evidence.evaluate_checker import (
    build_retrieval_result,
    load_inputs,
)

BASELINE = Path("evals/reports/retrieval_v3b_results.jsonl")
REFERENCE = Path("evals/reports/evidence_v3b_full.json")


async def collect(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)

    if (
        settings.qdrant_retrieval_mode != "hybrid"
        or not settings.retrieval_reranking_enabled
        or settings.reranker_candidate_k != 50
    ):
        raise RuntimeError(
            "Expected V3B hybrid + reranker configuration."
        )

    rows, details = load_inputs(
        BASELINE,
        REFERENCE,
    )

    incomplete = sorted(
        question_id
        for question_id, detail in details.items()
        if detail["metrics"]["FullEvidenceCoverage@10"] == 0
    )

    if args.question_id:
        if args.question_id not in incomplete:
            raise ValueError(
                "Question is not evidence-incomplete."
            )
        selected = [args.question_id]
    else:
        selected = random.Random(args.seed).sample(
            incomplete,
            min(args.limit, len(incomplete)),
        )

    print("Evidence-incomplete questions:", len(incomplete))
    print("Selected:", selected)

    retrieval_service = build_read_only_retrieval_service()
    refiner = QueryRefiner(
        llm_provider=get_llm_provider(),
    )

    for index, question_id in enumerate(selected, 1):
        if index > 1:
            await asyncio.sleep(args.pause_seconds)

        print(f"\n[{index}/{len(selected)}] {question_id}")
        row = rows[question_id]
        initial_result = build_retrieval_result(row)

        start = perf_counter()
        refinement = await refiner.refine(initial_result)

        attempted = False
        applied = False
        error = None

        print("Original:", row["question"])
        print("Refined:", refinement.query)

        if refinement.query is not None:
            attempted = True
            try:
                result = await retrieval_service.retrieve(
                    query=row["question"],
                    subqueries=(refinement.query,),
                    k=10,
                    document_id=None,
                )

                if result.has_context:
                    row["retrieved_chunks"] = [
                        {
                            "rank": chunk.rank,
                            "citation_id": chunk.citation_id,
                            "document_id": chunk.document_id,
                            "chunk_id": chunk.chunk_id,
                            "content": chunk.content,
                            "filename": chunk.filename,
                            "page_number": chunk.page_number,
                        }
                        for chunk in result.chunks
                    ]
                    applied = True
            except AppError as exc:
                error = type(exc).__name__

        extra_latency = (perf_counter() - start) * 1000

        row["adaptive"] = {
            "oracle_selected": True,
            "retry_attempted": attempted,
            "retry_applied": applied,
            "refinement": refinement.query,
            "refinement_source": refinement.source,
            "baseline_latency_ms": row["latency_ms"],
            "additional_latency_ms": extra_latency,
            "error": error,
        }
        row["latency_ms"] += extra_latency

        print("Retry applied:", applied)
        print(f"Additional latency: {extra_latency:.2f} ms")

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open("x", encoding="utf-8") as file:
        for row in rows.values():
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    print("\nReport:", args.output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--question-id",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=60,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive.")
    if args.pause_seconds < 0:
        parser.error("--pause-seconds must be non-negative.")

    asyncio.run(collect(args))


if __name__ == "__main__":
    main()
