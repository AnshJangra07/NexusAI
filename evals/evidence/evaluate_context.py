"""Replay the production context optimizer on frozen top-10 retrieval reports.

Offline diagnostic: no generation, embedding, vector-store or judge calls.
Only the retrieved chunks are supplied to the optimizer; anchors are used
after selection to measure evidence loss.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from backend.app.agents import context_optimizer
from backend.app.agents.context_optimizer import ContextOptimizer
from backend.app.retrieval import RetrievalResult, RetrievedChunk
from backend.app.retrieval import context as context_formatter
from backend.app.retrieval.context import build_source_context
from evals.dataset import DATASET_PATH
from evals.evidence.alignment import SourceMap
from evals.evidence.evaluate import digest, evaluate, index, score
from evals.evidence.export_sources import DEFAULT

TOP_K = 10
DEFAULT_RESULTS = (
    Path("evals/reports/retrieval_v3b_results.jsonl"),
    Path("evals/reports/retrieval_v4a_results.jsonl"),
)
DEFAULT_BUDGETS = (12_000, 16_000, 24_000)
LABELS = Path("evals/evidence/anchors.jsonl")
OUTPUT = Path("evals/reports/context_budget_ablation.json")
METADATA_NOTE = (
    "Character counts use the production source formatter and available "
    "metadata only. Legacy reports lacking filename/page fields cannot "
    "reconstruct exact production context lengths. No system prompt, "
    "question or generation token budget is included."
)


def validate_budgets(budgets, generation_limit):
    if generation_limit < 1 or not budgets:
        raise ValueError("A positive generation limit and budgets are required.")
    if len(set(budgets)) != len(budgets):
        raise ValueError("Context budgets must be unique.")
    if any(not 1 <= budget <= generation_limit for budget in budgets):
        raise ValueError("Budgets must be positive and <= generation limit.")
    return sorted(budgets)


def build_result(row):
    """Restore production dataclasses without consulting the golden labels."""
    if row["top_k"] != TOP_K or len(row["retrieved_chunks"]) > TOP_K:
        raise ValueError(f"Expected a frozen top-{TOP_K} row: {row['question_id']}")
    chunks = []
    citations = set()
    for rank, raw in enumerate(row["retrieved_chunks"], 1):
        citation_id = raw["citation_id"]
        if (raw["rank"] != rank or not raw["document_id"]
                or not raw["chunk_id"] or not isinstance(citation_id, str)
                or not citation_id or citation_id in citations):
            raise ValueError(f"Invalid chunk identity in {row['question_id']}")
        citations.add(citation_id)
        metadata = dict(raw.get("metadata") or {})
        chunks.append(RetrievedChunk(
            citation_id=citation_id,
            rank=rank,
            content=raw["content"],
            document_id=raw["document_id"],
            chunk_id=raw["chunk_id"],
            filename=raw.get("filename", metadata.get("filename")),
            page_number=raw.get("page_number", metadata.get("page_number")),
            metadata=metadata,
        ))
    result_chunks = tuple(chunks)
    return RetrievalResult(
        query=row["question"],
        chunks=result_chunks,
        context=build_source_context(result_chunks),
    )


def evidence_chunks(result):
    # Keep original citation IDs and ranks. The score function consumes the
    # selected context in order; omitted sources never enter the evaluator.
    return [
        {"document_id": chunk.document_id, "chunk_id": chunk.chunk_id,
         "content": chunk.content, "rank": chunk.rank}
        for chunk in result.chunks
    ]


def measure(result, facts, source_map):
    metrics, missed = score(facts, evidence_chunks(result), TOP_K, source_map)
    return {
        "metrics": metrics,
        "missed_fact_numbers": missed,
        "fact_count": len(facts),
        "covered_facts": len(facts) - len(missed),
        "characters": len(result.context),
        "chunk_count": len(result.chunks),
        "citations": [chunk.citation_id for chunk in result.chunks],
    }


def compare_budget(result, before, facts, source_map, budget, generation_limit):
    optimized = ContextOptimizer(max_context_characters=budget).optimize(
        result, generation_limit=generation_limit
    )
    after = measure(optimized.result, facts, source_map)
    if after["characters"] > min(budget, generation_limit):
        raise AssertionError("Production optimizer exceeded the context budget.")
    if not set(before["missed_fact_numbers"]) <= set(after["missed_fact_numbers"]):
        raise AssertionError("Removing unchanged chunks cannot recover missing evidence.")
    after.update(
        lost_fact_numbers=sorted(
            set(after["missed_fact_numbers"]) - set(before["missed_fact_numbers"])
        ),
        lost_full_coverage=bool(
            before["metrics"]["FullEvidenceCoverage@10"]
            and not after["metrics"]["FullEvidenceCoverage@10"]
        ),
        new_empty_context=bool(before["characters"] and not after["characters"]),
        duplicate_citations=list(optimized.duplicate_citations),
        budget_excluded_citations=list(optimized.budget_excluded_citations),
        empty_citations=list(optimized.empty_citations),
    )
    return after


def summarize(records, baseline=None):
    values = list(records.values())
    if not values:
        raise ValueError("No questions to summarize.")
    result = {
        "metrics": {
            name: mean(row["metrics"][name] for row in values)
            for name in values[0]["metrics"]
        },
        "covered_facts": sum(row["covered_facts"] for row in values),
        "total_facts": sum(row["fact_count"] for row in values),
        "total_characters": sum(row["characters"] for row in values),
        "mean_characters": mean(row["characters"] for row in values),
        "max_characters": max(row["characters"] for row in values),
        "mean_chunks": mean(row["chunk_count"] for row in values),
        "empty_contexts": sum(not row["characters"] for row in values),
    }
    if baseline is not None:
        if records.keys() != baseline.keys():
            raise ValueError("Baseline and budget must use identical questions.")
        base_chars = sum(row["characters"] for row in baseline.values())
        base_covered = sum(row["covered_facts"] for row in baseline.values())
        result.update(
            character_reduction=(
                1 - result["total_characters"] / base_chars if base_chars else 0.0
            ),
            evidence_retention=(
                result["covered_facts"] / base_covered if base_covered else None
            ),
            lost_facts=base_covered - result["covered_facts"],
            questions_losing_evidence=[
                key for key, row in records.items() if row["lost_fact_numbers"]
            ],
            questions_losing_full_coverage=[
                key for key, row in records.items() if row["lost_full_coverage"]
            ],
            new_empty_contexts=[
                key for key, row in records.items() if row["new_empty_context"]
            ],
            duplicates_removed=sum(len(row["duplicate_citations"]) for row in values),
            budget_excluded=sum(len(row["budget_excluded_citations"]) for row in values),
        )
    return result


def lossless(summary):
    return (
        summary["lost_facts"] == 0
        and not summary["questions_losing_evidence"]
        and not summary["new_empty_contexts"]
    )


def replay(path, dataset, labels, sources, gold, source_map, budgets, generation_limit):
    # Reuse the existing full evidence validation (dataset, labels, source
    # manifest, question IDs, relevance IDs and anchor alignment).
    validated = evaluate(dataset, labels, path, sources, partial=False, deepeval=False)
    baseline = {}
    variants = {str(budget): {} for budget in budgets}
    metadata = {
        "chunks": 0,
        "chunks_with_filename": 0,
        "chunks_with_page_number": 0,
    }

    for key, row in index(path).items():
        result = build_result(row)
        metadata["chunks"] += len(result.chunks)
        metadata["chunks_with_filename"] += sum(bool(c.filename) for c in result.chunks)
        metadata["chunks_with_page_number"] += sum(
            c.page_number is not None for c in result.chunks
        )
        facts = gold[key]["facts"]
        before = measure(result, facts, source_map)
        if before["missed_fact_numbers"] != validated["details"][key]["missed_fact_numbers"]["10"]:
            raise AssertionError(f"Baseline evidence mismatch for {key}")
        baseline[key] = before

        for budget in budgets:
            variants[str(budget)][key] = compare_budget(
                result, before, facts, source_map, budget, generation_limit
            )

    summaries = {key: summarize(rows, baseline) for key, rows in variants.items()}
    return {
        "results_path": str(path),
        "questions": len(baseline),
        "sha256": validated["sha256"],
        "label_status": validated["label_status"],
        "metadata_coverage": metadata,
        "baseline": summarize(baseline),
        "budgets": summaries,
        "details": {
            key: {"baseline": row, "budgets": {
                budget: variants[budget][key] for budget in variants
            }}
            for key, row in baseline.items()
        },
    }


def run(args):
    budgets = validate_budgets(args.budgets, args.generation_limit)
    if args.output.exists():
        raise FileExistsError(args.output)
    if len({path.resolve() for path in args.results}) != len(args.results):
        raise ValueError("Duplicate results paths.")
    gold = index(args.labels)
    with ZipFile(args.sources) as archive:
        source_map = SourceMap([json.loads(line) for line in archive.open("sources.jsonl")])

    runs = [
        replay(path, args.dataset, args.labels, args.sources, gold,
               source_map, budgets, args.generation_limit)
        for path in args.results
    ]
    common_lossless = [
        budget for budget in budgets
        if all(lossless(item["budgets"][str(budget)]) for item in runs)
    ]
    report = {
        "diagnostic": True,
        "metadata_note": METADATA_NOTE,
        "generation_limit": args.generation_limit,
        "budgets": budgets,
        "code_sha256": {
            "optimizer": digest(Path(context_optimizer.__file__)),
            "formatter": digest(Path(context_formatter.__file__)),
            "evaluator": digest(Path(__file__)),
        },
        "smallest_lossless_tested_budget": min(common_lossless, default=None),
        "runs": runs,
    }

    for item in runs:
        print(f"\n{item['results_path']} ({item['questions']} questions)")
        print(f"{'Budget':>10} {'ER@10':>9} {'Full@10':>9} "
              f"{'Mean chars':>12} {'Saved %':>9} {'Lost facts':>11}")
        for label, summary in [("raw", item["baseline"]), *item["budgets"].items()]:
            metrics = summary["metrics"]
            print(f"{label:>10} {metrics['EvidenceRecall@10']:9.4f} "
                  f"{metrics['FullEvidenceCoverage@10']:9.4f} "
                  f"{summary['mean_characters']:12.1f} "
                  f"{100 * summary.get('character_reduction', 0):9.2f} "
                  f"{summary.get('lost_facts', 0):11}")
    print("\nSmallest lossless tested budget across inputs:",
          report["smallest_lossless_tested_budget"])
    print(METADATA_NOTE)
    print("Diagnostic only: evidence labels are pending independent review.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print("Report:", args.output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--budgets", nargs="+", type=int, default=DEFAULT_BUDGETS)
    parser.add_argument("--generation-limit", type=int, default=24_000)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--sources", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
