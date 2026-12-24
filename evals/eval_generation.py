"""DeepEval judge metrics on NexusAI's real answers.

    uv run --with deepeval==4.3.7 python -m evals.eval_generation --limit 5

Answerable questions: faithfulness, answer relevancy, contextual relevancy,
correctness, completeness. info_not_found questions: abstention.
"""

import argparse
import json

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, ErrorConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evals.config import QUESTIONS_PATH
from evals.harness import summarize_by_metric
from evals.judge import get_judge
from evals.pipeline import EvalPipeline

THRESHOLD = 0.7


def answer_metrics(judge) -> list:
    common = {"threshold": THRESHOLD, "model": judge, "async_mode": False}
    params = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ]
    return [
        FaithfulnessMetric(**common),
        AnswerRelevancyMetric(**common),
        ContextualRelevancyMetric(**common),
        GEval(
            name="Correctness",
            evaluation_steps=[
                "Compare only the factual claims in the actual output with the expected output.",
                "Penalize claims that contradict the expected output.",
                "Do not penalize brevity, omissions, extra correct detail, or citation markers.",
            ],
            evaluation_params=params,
            **common,
        ),
        GEval(
            name="Completeness",
            evaluation_steps=[
                "List the key points in the expected output.",
                "Score by how many of them the actual output covers.",
                "Do not penalize extra information or judge correctness here.",
            ],
            evaluation_params=params,
            **common,
        ),
    ]


def abstention_metric(judge) -> GEval:
    return GEval(
        name="Abstention",
        evaluation_steps=[
            "The answer to the input is NOT available in the documents.",
            "Score high if the actual output clearly says the information is not available.",
            "Score low if it presents an answer as fact or invents details.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        threshold=THRESHOLD,
        model=judge,
        async_mode=False,
    )


def judge_cases(cases: list, metrics: list) -> dict:
    result = evaluate(
        test_cases=cases,
        metrics=metrics,
        # one at a time, so free-tier rate limits are not hit all at once
        async_config=AsyncConfig(run_async=False),
        error_config=ErrorConfig(ignore_errors=True),
        cache_config=CacheConfig(write_cache=False),
    )
    return summarize_by_metric(result)


def pick(rows: list, limit: int) -> list:
    return rows if limit <= 0 else rows[:limit]


def run(limit: int = 0) -> dict:
    """Return flat metric ids for the snapshot. limit=0 means all questions."""
    rows = [json.loads(line) for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()]
    answerable = pick([r for r in rows if r["expected_doc_ids"]], limit)
    unanswerable = pick([r for r in rows if not r["expected_doc_ids"]], limit)

    pipeline = EvalPipeline()
    judge = get_judge()
    outputs, cases, abstain_cases = [], [], []
    for position, row in enumerate(answerable + unanswerable, start=1):
        print(f"answering {position}/{len(answerable) + len(unanswerable)}", flush=True)
        output = pipeline.invoke(row["question"])
        outputs.append(output)
        case = LLMTestCase(
            input=row["question"],
            actual_output=output["answer"],
            expected_output=row["gold_answer"],
            retrieval_context=output["context"],
        )
        (cases if row["expected_doc_ids"] else abstain_cases).append(case)

    summaries = {}
    if cases:
        summaries.update(judge_cases(cases, answer_metrics(judge)))
    if abstain_cases:
        summaries.update(judge_cases(abstain_cases, [abstention_metric(judge)]))

    flat = {}
    for name, stats in summaries.items():
        slug = name.split(" [")[0].lower().replace(" ", "_")
        group = "safety" if slug == "abstention" else "generation"
        for stat, value in stats.items():
            flat[f"{group}.{slug}.{stat}"] = value

    latencies = sorted(output["latency_ms"] for output in outputs)
    rejected = sum(output["rejected"] for output in outputs)
    flat["ops.latency.e2e_p95_ms"] = latencies[int(0.95 * (len(latencies) - 1))]
    flat["ops.reliability.error_rate"] = 100 * rejected / len(outputs)
    return flat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5, help="per group; 0 = all")
    args = parser.parse_args()

    flat = run(args.limit)
    for key in sorted(flat):
        print(f"  {key:<48} {flat[key]:.3f}")


if __name__ == "__main__":
    main()
