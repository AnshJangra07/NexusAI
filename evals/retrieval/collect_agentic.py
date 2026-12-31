import argparse
import asyncio
import json

from collections import Counter
from pathlib import Path
from time import perf_counter

from backend.app.agents.graph import build_rag_graph
from backend.app.agents.query_analyzer import QueryAnalyzer
from backend.app.agents.query_decomposer import QueryDecomposer
from backend.app.core.config import settings
from backend.app.llms.factory import get_llm_provider

from evals.checkpoint import (
    EvaluationCheckpoint,
    create_fingerprint,
    file_hash,
)
from evals.config import build_read_only_retrieval_service
from evals.dataset import DATASET_PATH, load_retrieval_dataset


TOP_K = 10
METRIC = "agentic_retrieval"

ROOT = Path(__file__).resolve().parents[2]

def build_fingerprint() -> str:

    code_paths = [
        "backend/app/agents/graph.py",
        "backend/app/agents/query_analyzer.py",
        "backend/app/agents/query_decomposer.py",
        "backend/app/retrieval/service.py",
        "backend/app/retrieval/fusion.py",
        "backend/app/retrieval/reranker.py",
        "backend/app/vectorstores/qdrant_store.py",
        "backend/app/llms/groq_provider.py",
        "backend/app/llms/chains.py",
        "evals/config.py",
        "evals/retrieval/collect_agentic.py",
    ]

    config = {
        "dataset_hash": file_hash(DATASET_PATH),
        "top_k": TOP_K,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.groq_llm_model,
        "temperature": settings.groq_llm_temperature,
        "max_output_tokens": settings.groq_llm_max_output_tokens,
        "embedding_model": settings.embedding_model_name,
        "embedding_normalize": settings.embedding_normalize,
        "retrieval_mode": settings.qdrant_retrieval_mode,
        "hybrid_prefetch_k": settings.qdrant_hybrid_prefetch_k,
        "reranking_enabled": settings.retrieval_reranking_enabled,
        "reranker_model": settings.reranker_model_name,
        "reranker_candidate_k": settings.reranker_candidate_k,
        "reranker_batch_size": settings.reranker_batch_size,
        "reranker_max_length": settings.reranker_max_length,
        "reranker_fp16": settings.reranker_fp16,
        "code_hashes": {
            path: file_hash(ROOT / path)
            for path in code_paths
        },
    }

    return create_fingerprint(config)

async def collect(
    limit: int | None,
    output: Path,
    checkpoint_path: Path,
):

    if output.resolve() == checkpoint_path.resolve():
        raise ValueError(
            "Output and checkpoint must be different files."
        )

    if settings.llm_provider != "groq":
        raise ValueError(
            "This benchmark is configured for Groq."
        )

    questions = load_retrieval_dataset()

    if limit is not None:
        questions = questions[:limit]

    checkpoint = EvaluationCheckpoint(
        path=checkpoint_path,
        fingerprint=build_fingerprint(),
    )

    retrieval_service = build_read_only_retrieval_service()

    llm_provider = get_llm_provider()

    graph = build_rag_graph(
        retrieval_service=retrieval_service,
        generation_service=None,
        query_analyzer=QueryAnalyzer(
            llm_provider=llm_provider,
        ),
        query_decomposer=QueryDecomposer(
            llm_provider=llm_provider,
        ),
    )

    rows = []

    for index, question in enumerate(questions, start=1):

        question_id = question.question_id

        print(
            f"[{index}/{len(questions)}] "
            f"{question_id}"
        )

        if checkpoint.is_completed(question_id, METRIC):

            record = checkpoint.records[
                (question_id, METRIC)
            ]

            rows.append(record["row"])

            print("Loaded from checkpoint.")
            continue

        start = perf_counter()

        state = await graph.ainvoke(
            {
                "query": question.question,
                "k": TOP_K,
                "document_id": None,
            }
        )

        latency_ms = (
            perf_counter() - start
        ) * 1000

        result = state["retrieval_result"]

        analysis = state["query_analysis"]

        queries = state.get(
            "retrieval_queries",
            (question.question,),
        )

        row = {
            "question_id": question_id,
            "question_type": question.question_type,
            "question": question.question,
            "expected_answer": question.expected_answer,
            "answer_facts": list(question.answer_facts),
            "relevant_document_ids": list(
                question.relevant_document_ids
            ),
            "top_k": TOP_K,
            "latency_ms": latency_ms,

            "agentic": {
                "route": analysis.route,
                "route_source": analysis.source,
                "plan_source": state.get(
                    "retrieval_plan_source"
                ),
                "query_count": len(queries),
                "retrieval_queries": list(queries),
            },

            "retrieved_chunks": [
                {
                    "rank": chunk.rank,
                    "document_id": chunk.document_id,
                    "chunk_id": chunk.chunk_id,
                    "content": chunk.content,
                    "citation_id": chunk.citation_id,
                }
                for chunk in result.chunks
            ],
        }

        checkpoint.save(
            {
                "question_id": question_id,
                "metric": METRIC,
                "status": "completed",
                "row": row,
            }
        )

        rows.append(row)

        print(
            f"Route: {analysis.route} | "
            f"Queries: {len(queries)} | "
            f"Latency: {latency_ms:.2f} ms"
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = output.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:

        for row in rows:

            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                ) + "\n"
            )

    temporary.replace(output)

    routes = Counter(
        row["agentic"]["route"]
        for row in rows
    )

    print("\nAGENTIC RETRIEVAL SUMMARY")
    print("=" * 50)

    print("Questions:", len(rows))
    print("Routes:", dict(routes))

    print(
        "Routing fallbacks:",
        sum(
            row["agentic"]["route_source"] == "fallback"
            for row in rows
        ),
    )

    print(
        "Planning fallbacks:",
        sum(
            row["agentic"]["plan_source"] == "fallback"
            for row in rows
        ),
    )

    print("Report:", output)
    print("Checkpoint:", checkpoint_path)

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    asyncio.run(
        collect(
            args.limit,
            args.output,
            args.checkpoint,
        )
    )


if __name__ == "__main__":
    main()