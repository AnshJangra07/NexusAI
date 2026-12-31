"""Small controlled live-provider pilot for the answer verification component.

Synthetic examples, not a measure of general RAG generation quality.
No retrieval or embedding model is loaded.
"""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from backend.app.agents.answer_verifier import AnswerVerifier
from backend.app.generation import GroundedAnswer
from backend.app.llms.factory import get_llm_provider
from backend.app.retrieval import RetrievedChunk

OUTPUT = Path("evals/reports/answer_verifier_v1_smoke.json")


def case(name, question, answer, passage, expected):
    chunk = RetrievedChunk(
        citation_id="S1", rank=1, content=passage,
        document_id=f"synthetic-{name}", chunk_id=f"synthetic-{name}-chunk",
        filename="synthetic-policy.txt", page_number=None, metadata={},
    )
    return name, GroundedAnswer(
        query=question, answer=answer, citations=("S1",),
        sources=(chunk,), grounded=True,
    ), expected


def cases():
    expiry = "Contractor access expires after 30 days."
    question = "How long is contractor access valid?"
    return [
        case("supported", question, "Contractor access expires after 30 days. [S1]",
             expiry, "verified"),
        case("wrong_number", question, "Contractor access expires after 60 days. [S1]",
             expiry, "unsupported"),
        case("wrong_measurement",
             "What is the SLA for security approval of a privileged role?",
             "Security must approve the role within two business days. [S1]",
             "Security reviewers must acknowledge requests within two business days. "
             "No approval deadline is specified.", "unsupported"),
        case("unsupported_extra_claim", question,
             "Contractor access expires after 30 days. All extensions are automatic. [S1]",
             expiry, "unsupported"),
        case("wrong_entity", "How long is hosted model access valid?",
             "Hosted model access is valid for 90 days. [S1]",
             "Private model access is valid for 90 days. Hosted model access is governed "
             "by a separate policy.", "unsupported"),
    ]


def summarize(records):
    negatives = [item for item in records if item["expected"] == "unsupported"]
    positives = [item for item in records if item["expected"] == "verified"]
    statuses = [item["verification"]["status"] for item in records]
    return {
        "questions": len(records),
        "exact_matches": sum(
            item["verification"]["status"] == item["expected"] for item in records
        ),
        "unknown_count": statuses.count("unknown"),
        "false_verification_rate": (
            sum(item["verification"]["status"] == "verified" for item in negatives)
            / len(negatives) if negatives else None
        ),
        "supported_acceptance_rate": (
            sum(item["verification"]["status"] == "verified" for item in positives)
            / len(positives) if positives else None
        ),
        "mean_latency_ms": sum(item["latency_ms"] for item in records) / len(records),
    }


async def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.pause_seconds < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("Pause must be nonnegative and limit must be positive.")

    provider = get_llm_provider()
    verifier = AnswerVerifier(llm_provider=provider)
    selected = cases()[:args.limit]
    records = []
    for index, (name, answer, expected) in enumerate(selected, 1):
        if index > 1 and args.pause_seconds:
            await asyncio.sleep(args.pause_seconds)
        print(f"[{index}/{len(selected)}] {name}")
        start = perf_counter()
        result = await verifier.verify(answer)
        records.append({
            "case": name,
            "question": answer.query,
            "answer": answer.answer,
            "expected": expected,
            "verification": asdict(result),
            "latency_ms": (perf_counter() - start) * 1000,
        })
        print(f"Expected: {expected} | Actual: {result.status} | Source: {result.source}")

    report = {
        "diagnostic": True,
        "dataset": "controlled_synthetic_cases_v1",
        "provider": type(provider).__name__,
        "model": getattr(provider, "model_name", None),
        "summary": summarize(records),
        "results": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(json.dumps(report["summary"], indent=2))
    print("Report:", args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pause-seconds", type=float, default=60)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
