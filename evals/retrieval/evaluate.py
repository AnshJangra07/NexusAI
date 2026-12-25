
import argparse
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


def get_metrics():

   return [
      RecallAtKMetric(k=5, threshold=0.7),
      RecallAtKMetric(k=10, threshold=0.8),

      PrecisionAtKMetric(k=5, threshold=0.0),
      PrecisionAtKMetric(k=10, threshold=0.0),

      HitAtKMetric(k=5, threshold=1.0),
      HitAtKMetric(k=10, threshold=1.0),

      MRRAtKMetric(k=10, threshold=0.5),
      NDCGAtKMetric(k=10, threshold=0.7),
   ]


def run_evaluation(input_path: Path, output_path: Path):

   rows = load_results(input_path)
   test_cases = build_test_cases(rows)
   metrics = get_metrics()

   print(f"Evaluating {len(test_cases)} questions.")

   results = evaluate(
      test_cases=test_cases,
      metrics=metrics,
   )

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
      "dataset": "EnterpriseRAG-Bench Confluence subset",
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

   args = parser.parse_args()

   run_evaluation(args.input, args.output)


if __name__ == "__main__":
   main()
