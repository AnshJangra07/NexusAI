import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from langchain_core.documents import Document

from backend.app.retrieval.fusion import reciprocal_rank_fusion
from evals.config import build_read_only_retrieval_service
from evals.evidence.alignment import SourceMap
from evals.evidence.evaluate import index, score

QUESTION_ID = "qst_0021"
TOP_K = 10
PROTECTED_K = 5
CANDIDATE_K = 50

BASELINE = Path("evals/reports/retrieval_v3b_results.jsonl")
ADAPTIVE = Path("evals/reports/retrieval_v5_oracle_smoke.jsonl")
AGENTIC = Path("evals/reports/retrieval_v4a_results.jsonl")
ANCHORS = Path("evals/evidence/anchors.jsonl")
SOURCES = Path("evals/data/docs/evidence_sources.zip")
OUTPUT = Path("evals/reports/ranking_ablation.json")


def chunk_key(document: Document) -> tuple[str, str]:
    return (
        document.metadata["document_id"],
        document.metadata["chunk_id"],
    )


def protected_ranking(
    candidates: list[Document],
    reranked: list[Document],
    protected_k: int = PROTECTED_K,
    final_k: int = TOP_K,
) -> list[Document]:
    if protected_k < 0 or final_k < 1 or protected_k > final_k:
        raise ValueError(
            "Expected 0 <= protected_k <= final_k and final_k >= 1."
        )

    candidate_keys = {chunk_key(document) for document in candidates}
    if len(candidate_keys) != len(candidates):
        raise ValueError("Candidate chunks must have unique identifiers.")

    reranked_keys = {chunk_key(document) for document in reranked}
    if reranked_keys != candidate_keys or len(reranked_keys) != len(reranked):
        raise ValueError("Reranked chunks must match the candidate pool.")

    selected = {
        chunk_key(document)
        for document in candidates[:protected_k]
    }

    for document in reranked:
        if len(selected) >= final_k:
            break
        selected.add(chunk_key(document))

    # Preserve the cross-encoder ordering among selected candidates.
    return [
        document
        for document in reranked
        if chunk_key(document) in selected
    ]


def documents_to_chunks(documents: list[Document]) -> list[dict]:
    return [
        {
            "rank": rank,
            "document_id": document.metadata["document_id"],
            "chunk_id": document.metadata["chunk_id"],
            "content": document.page_content,
        }
        for rank, document in enumerate(documents, 1)
    ]


def load_source_map() -> SourceMap:
    with ZipFile(SOURCES) as archive:
        source_rows = [
            json.loads(line)
            for line in archive.open("sources.jsonl")
        ]
    return SourceMap(source_rows)


def evaluate_ranking(
    *,
    question_id: str,
    strategy: str,
    documents: list[Document],
    facts: list[dict],
    source_map: SourceMap,
) -> dict:
    chunks = documents_to_chunks(documents[:TOP_K])
    metrics = {}
    missed_facts = {}
    for k in (5, 10):
        values, missed = score(
            facts,
            chunks,
            k,
            source_map,
        )
        metrics.update(values)
        missed_facts[str(k)] = missed

    record = {
        "question_id": question_id,
        "strategy": strategy,
        "metrics": metrics,
        "missed_facts": missed_facts,
        "retrieved_chunks": chunks,
    }
    print(
        f"{question_id} | {strategy:24} "
        f"ER@10={metrics['EvidenceRecall@10']:.4f}"
    )
    return record


def run(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)

    baseline_rows = index(BASELINE)
    adaptive_rows = index(ADAPTIVE)
    anchor_rows = index(ANCHORS)
    agentic_rows = None if args.smoke else index(AGENTIC)

    if agentic_rows is not None and set(agentic_rows) != set(baseline_rows):
        raise ValueError("Question IDs mismatch.")

    if args.smoke:
        if QUESTION_ID not in baseline_rows:
            raise ValueError(f"Missing smoke question {QUESTION_ID}.")
        question_ids = [QUESTION_ID]
    else:
        question_ids = list(baseline_rows)

    source_map = load_source_map()
    service = build_read_only_retrieval_service()
    reranker = service.reranker

    if reranker is None:
        raise RuntimeError("Reranker must be enabled.")

    records = []

    for question_id in question_ids:
        baseline = baseline_rows[question_id]
        if question_id not in anchor_rows:
            raise ValueError(f"Missing evidence anchors for {question_id}.")

        adaptive = adaptive_rows.get(question_id)
        if adaptive is not None and adaptive["question"] != baseline["question"]:
            raise ValueError(f"Question mismatch for {question_id}.")

        query = baseline["question"]
        if args.smoke:
            queries = [query]
            refined_query = (
                adaptive.get("adaptive", {}).get("refinement")
                if adaptive is not None
                else None
            )
            if refined_query:
                queries.append(refined_query)
        else:
            plan = agentic_rows[question_id]
            if plan["question"] != baseline["question"]:
                raise ValueError("Question mismatch.")
            queries = plan["agentic"]["retrieval_queries"]

        query, _ = service.validate_request(
            query=query,
            k=TOP_K,
        )
        queries = service._build_search_queries(
            query,
            tuple(queries[1:]),
        )
        candidate_lists = [
            service.vector_store.similarity_search(
                search_query,
                k=CANDIDATE_K,
            )
            for search_query in queries
        ]
        fused_candidates = (
            candidate_lists[0]
            if len(candidate_lists) == 1
            else reciprocal_rank_fusion(candidate_lists)
        )
        candidates = fused_candidates[:CANDIDATE_K]
        reranked = reranker.rerank(query, candidates)
        facts = anchor_rows[question_id]["facts"]

        protected = protected_ranking(
            candidates,
            reranked,
            protected_k=PROTECTED_K,
            final_k=TOP_K,
        )
        strategies = {
            "rrf_top10": candidates[:TOP_K],
            "reranked_top10": reranked[:TOP_K],
            "protected_top5": protected,
            "balanced_fusion": reciprocal_rank_fusion(
                [candidates, reranked]
            )[:TOP_K],
            "conditional_protection": (
                protected
                if len(queries) > 1
                else reranked[:TOP_K]
            ),
        }

        for strategy, documents in strategies.items():
            records.append(
                evaluate_ranking(
                    question_id=question_id,
                    strategy=strategy,
                    documents=documents,
                    facts=facts,
                    source_map=source_map,
                )
            )

    summary = {}
    for name in sorted({record["strategy"] for record in records}):
        group = [
            record
            for record in records
            if record["strategy"] == name
        ]
        summary[name] = {
            metric: mean(
                record["metrics"][metric]
                for record in group
            )
            for metric in group[0]["metrics"]
        }

    print("\nRANKING ABLATION SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2))

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(
            {
                "questions": len(question_ids),
                "smoke": args.smoke,
                "summary": summary,
                "results": records,
            },
            file,
            indent=2,
        )
    print("\nReport:", args.output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"Evaluate only {QUESTION_ID}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
