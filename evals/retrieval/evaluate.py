
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from deepeval import evaluate
from deepeval.test_case import LLMTestCase

from evals.retrieval.metrics import (
   RecallAtKMetric,
   PrecisionAtKMetric,
   HitAtKMetric,
   MRRAtKMetric,
   NDCGAtKMetric,
)


from evals.thresholds import METRIC_CONTRACT, POLICY_PATH, load_policy
from evals.corpus import active_corpus


REPORTS_DIR = (
   Path(__file__).resolve().parents[1] / "reports"
)


def load_results(path: Path):

   with path.open(encoding="utf-8") as file:
      rows = [
         json.loads(line)
         for line in file
         if line.strip()
      ]

   if not rows:
      raise ValueError("No retrieval results found.")

   return rows


def build_test_cases(rows):

   test_cases = []

   for row in rows:

      if row["top_k"] < 10:
         raise ValueError(
               "Evaluation requires retrieval depth >= 10."
         )

      chunks = row["retrieved_chunks"]

      test_cases.append(
         LLMTestCase(
               input=row["question"],
               actual_output="",
               expected_output=row["expected_answer"],
               retrieval_context=[
                  chunk["content"]
                  for chunk in chunks
               ],
               additional_metadata={
                  "question_id": row["question_id"],
                  "question_type": row["question_type"],
                  "relevant_document_ids": (
                     row["relevant_document_ids"]
                  ),
                  "retrieved_document_ids": [
                     chunk["document_id"]
                     for chunk in chunks
                  ],
                  "retrieved_chunk_ids": [
                     chunk["chunk_id"]
                     for chunk in chunks
                  ],
               },
         )
      )

   return test_cases


def get_metrics(policy_path: Path = POLICY_PATH):

   thresholds = load_policy(policy_path)["diagnostic"]

   return [
      RecallAtKMetric(k=5, threshold=thresholds["Recall@5"]),
      RecallAtKMetric(k=10, threshold=thresholds["Recall@10"]),
      PrecisionAtKMetric(k=5, threshold=thresholds["Precision@5"]),
      PrecisionAtKMetric(k=10, threshold=thresholds["Precision@10"]),
      HitAtKMetric(k=5, threshold=thresholds["Hit@5"]),
      HitAtKMetric(k=10, threshold=thresholds["Hit@10"]),
      MRRAtKMetric(k=10, threshold=thresholds["MRR@10"]),
      NDCGAtKMetric(k=10, threshold=thresholds["nDCG@10"]),
   ]


def run_evaluation(input_path: Path, output_path: Path, policy_path: Path = POLICY_PATH):

   input_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
   rows = load_results(input_path)
   test_cases = build_test_cases(rows)
   metrics = get_metrics(policy_path)

   print(f"Evaluating {len(test_cases)} questions.")
   print("DeepEval case thresholds are diagnostic; use evals.regression for dataset gates.")

   results = evaluate(
      test_cases=test_cases,
      metrics=metrics,
   )

   if input_hash != hashlib.sha256(input_path.read_bytes()).hexdigest():
      raise RuntimeError("Retrieval results changed during evaluation.")

   # DeepEval returns the test case input alongside metrics. Prevent positional
   # misattribution if test results are returned in a different order.
   for row, result in zip(rows, results.test_results, strict=True):
      reported_input = getattr(result, "input", None)
      if reported_input is not None and reported_input != row["question"]:
         raise RuntimeError("DeepEval test result order does not match the input questions.")

   summary = {}

   for metric in metrics:

      scores = [
         metric_data.score
         for test_result in results.test_results
         for metric_data in test_result.metrics_data
         if metric_data.name == metric.__name__
         and metric_data.score is not None
         and not metric_data.error
      ]

      if len(scores) != len(test_cases):
         raise RuntimeError(
               f"Incomplete evaluation for "
               f"{metric.__name__}: "
               f"{len(scores)}/{len(test_cases)}"
         )

      summary[metric.__name__] = mean(scores)

   latencies = [
      row["latency_ms"]
      for row in rows
   ]

   report = {
      "dataset": (
         "EnterpriseRAG-Bench multisource v1"
         if active_corpus()
         else "EnterpriseRAG-Bench Confluence subset"
      ),
      "metric_contract": METRIC_CONTRACT,
      "input_sha256": input_hash,
      "diagnostic_policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
      "questions_evaluated": len(test_cases),
      "metrics": summary,
      "latency_ms": {
         "mean": mean(latencies),
         "median": median(latencies),
         "min": min(latencies),
         "max": max(latencies),
      },
      "test_results": [
         {
            "question_id": row["question_id"],
            "question_type": row["question_type"],
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            "latency_ms": row["latency_ms"],
            "metrics": [
                  {
                     "name": metric.name,
                     "score": metric.score,
                     "threshold": metric.threshold,
                     "success": metric.success,
                     "reason": metric.reason,
                     "error": metric.error,
                  }
                  for metric in result.metrics_data
            ],
         }
         for row, result in zip(
            rows,
            results.test_results,
            strict=True,
         )
      ],
   }

   output_path.parent.mkdir(
      parents=True,
      exist_ok=True,
   )

   output_path.write_text(
      json.dumps(
         report,
         indent=2,
         ensure_ascii=False,
      ),
      encoding="utf-8",
   )

   print("\nRETRIEVAL EVALUATION SUMMARY")
   print("=" * 50)

   for name, score in summary.items():
      print(f"{name:<20} {score:.4f}")

   print(f"\nMean latency: {mean(latencies):.2f} ms")
   print(f"Median latency: {median(latencies):.2f} ms")
   print(f"\nReport saved to: {output_path}")


def main():

   parser = argparse.ArgumentParser()

   parser.add_argument(
      "--input",
      type=Path,
      default=REPORTS_DIR / "retrieval_results.jsonl",
   )

   parser.add_argument(
      "--output",
      type=Path,
      default=REPORTS_DIR / "retrieval_metrics.json",
   )

   parser.add_argument("--policy", type=Path, default=POLICY_PATH)
   args = parser.parse_args()

   run_evaluation(args.input, args.output, args.policy)


if __name__ == "__main__":
   main()
