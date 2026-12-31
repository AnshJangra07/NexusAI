import json
from pathlib import Path
from zipfile import ZipFile

from langchain_core.documents import Document

from backend.app.retrieval.fusion import reciprocal_rank_fusion
from evals.config import build_read_only_retrieval_service
from evals.evidence.alignment import SourceMap
from evals.evidence.evaluate import index, score

QUESTION_ID = "qst_0021"

BASELINE = Path("evals/reports/retrieval_v3b_results.jsonl")
ADAPTIVE = Path("evals/reports/retrieval_v5_oracle_smoke.jsonl")
ANCHORS = Path("evals/evidence/anchors.jsonl")
SOURCES = Path("evals/data/docs/evidence_sources.zip")
OUTPUT = Path("evals/reports/candidate_trace_qst_0021.json")


def documents_to_chunks(documents: list[Document]) -> list[dict]:
    return [
        {
            "rank": rank,
            "document_id": document.metadata.get("document_id"),
            "chunk_id": document.metadata.get("chunk_id"),
            "content": document.page_content,
        }
        for rank, document in enumerate(documents, 1)
    ]


def evaluate_stage(
    name: str,
    chunks: list[dict],
    facts: list[dict],
    source_map: SourceMap,
) -> dict:
    candidate_count = len(chunks)
    k = max(1, candidate_count)

    metrics, missed = score(
        facts,
        chunks,
        k,
        source_map,
    )

    first_evidence_rank = None

    for rank in range(1, candidate_count + 1):
        prefix_metrics, _ = score(
            facts,
            chunks,
            rank,
            source_map,
        )

        if prefix_metrics[f"EvidenceHit@{rank}"]:
            first_evidence_rank = rank
            break

    result = {
        "stage": name,
        "candidate_count": candidate_count,
        "evidence_recall": metrics[f"EvidenceRecall@{k}"],
        "full_coverage": metrics[f"FullEvidenceCoverage@{k}"],
        "first_evidence_rank": first_evidence_rank,
        "missed_facts": missed,
    }

    print(
        f"{name:30} "
        f"N={candidate_count:<4} "
        f"Recall={result['evidence_recall']:.4f} "
        f"First evidence rank={first_evidence_rank}"
    )

    return result


def main() -> None:
    baseline = index(BASELINE)[QUESTION_ID]
    adaptive = index(ADAPTIVE)[QUESTION_ID]
    facts = index(ANCHORS)[QUESTION_ID]["facts"]

    with ZipFile(SOURCES) as archive:
        source_rows = [
            json.loads(line)
            for line in archive.open("sources.jsonl")
        ]

    source_map = SourceMap(source_rows)
    query = baseline["question"]

    if adaptive["question"] != query:
        raise ValueError("Question mismatch.")

    refined_query = adaptive["adaptive"]["refinement"]

    if not refined_query:
        raise ValueError("Missing refined query.")

    service = build_read_only_retrieval_service()
    store = service.vector_store
    reranker = service.reranker

    if reranker is None:
        raise RuntimeError("Reranker must be enabled.")

    print("\nCANDIDATE TRACE")
    print("=" * 80)

    original_candidates = store.similarity_search(
        query,
        k=50,
    )
    refined_candidates = store.similarity_search(
        refined_query,
        k=50,
    )
    fused_candidates = reciprocal_rank_fusion(
        [
            original_candidates,
            refined_candidates,
        ]
    )
    reranker_candidates = fused_candidates[:50]
    ranked_candidates = reranker.rerank(
        query,
        reranker_candidates,
    )

    stages = [
        (
            "Baseline final top 10",
            baseline["retrieved_chunks"],
        ),
        (
            "Original candidates",
            documents_to_chunks(original_candidates),
        ),
        (
            "Refined candidates",
            documents_to_chunks(refined_candidates),
        ),
        (
            "Fused candidates",
            documents_to_chunks(fused_candidates),
        ),
        (
            "RRF top 50",
            documents_to_chunks(reranker_candidates),
        ),
        (
            "Reranked full pool",
            documents_to_chunks(ranked_candidates),
        ),
        (
            "Reranked top 10",
            documents_to_chunks(ranked_candidates[:10]),
        ),
    ]

    results = [
        evaluate_stage(
            name,
            chunks,
            facts,
            source_map,
        )
        for name, chunks in stages
    ]

    print("\nDOCUMENT-AWARE EXPANSION")
    print("=" * 80)

    selected_documents = list(
        dict.fromkeys(
            chunk["document_id"]
            for chunk in baseline["retrieved_chunks"]
            if chunk.get("document_id")
        )
    )[:3]

    initial_documents = [
        Document(
            page_content=chunk["content"],
            metadata={
                "document_id": chunk["document_id"],
                "chunk_id": chunk["chunk_id"],
            },
        )
        for chunk in baseline["retrieved_chunks"]
    ]

    ranked_lists = [initial_documents]

    for document_id in selected_documents:
        candidates = store.similarity_search(
            query,
            k=8,
            document_id=document_id,
        )
        ranked_lists.append(candidates)

        results.append(
            evaluate_stage(
                f"Scoped {document_id}",
                documents_to_chunks(candidates),
                facts,
                source_map,
            )
        )

    expanded_candidates = reciprocal_rank_fusion(ranked_lists)

    results.append(
        evaluate_stage(
            "Expanded candidate pool",
            documents_to_chunks(expanded_candidates),
            facts,
            source_map,
        )
    )

    expanded_ranked = reranker.rerank(
        query,
        expanded_candidates,
    )

    results.append(
        evaluate_stage(
            "Expanded reranked top 10",
            documents_to_chunks(expanded_ranked[:10]),
            facts,
            source_map,
        )
    )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT.open("x", encoding="utf-8") as file:
        json.dump(
            {
                "question_id": QUESTION_ID,
                "selected_documents": selected_documents,
                "stages": results,
            },
            file,
            indent=2,
        )

    print("\nReport:", OUTPUT)


if __name__ == "__main__":
    main()



# uv run --no-sync python -m evals.retrieval.trace_candidates
