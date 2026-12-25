
import argparse
import json
import logging

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from deepeval.metrics import (
   ContextualPrecisionMetric,
   ContextualRecallMetric,
   ContextualRelevancyMetric,
)

from deepeval.test_case import LLMTestCase

from evals.checkpoint import (
   EvaluationCheckpoint,
   create_fingerprint,
   file_hash,
)

from evals.judge import GroqJudge


REPORTS_DIR = (
   Path(__file__).resolve().parents[1] / "reports"
)

METRIC_CLASSES = {
   "contextual_precision": ContextualPrecisionMetric,
   "contextual_recall": ContextualRecallMetric,
   "contextual_relevancy": ContextualRelevancyMetric,
}

THRESHOLD = 0.7


def load_results(path: Path):

   with path.open(encoding="utf-8") as file:

      rows = [
         json.loads(line)
         for line in file
         if line.strip()
      ]

   if not rows:
      raise ValueError("No retrieval results found.")

   ids = [row["question_id"] for row in rows]

   if len(ids) != len(set(ids)):
      raise ValueError("Duplicate question IDs.")

   return rows


def build_test_case(row, top_k):

   if row["top_k"] < top_k:
      raise ValueError(
         "Requested K exceeds collected retrieval depth."
      )

   chunks = row["retrieved_chunks"][:top_k]

   return LLMTestCase(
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
      },
   )


def create_metric(name, judge):

   metric_class = METRIC_CLASSES[name]

   return metric_class(
      model=judge,
      threshold=THRESHOLD,
      include_reason=False,  # We can set it to TRUE to know the reasons.
      async_mode=False,
   )


def evaluate_metric(
   metric_name,
   test_case,
   row,
   judge,
   top_k,
):

   metric = create_metric(metric_name, judge)

   usage_before = judge.usage_summary()

   started = perf_counter()

   record = {
      "question_id": row["question_id"],
      "question_type": row["question_type"],
      "metric": metric_name,
      "top_k": top_k,
      "judge_model": judge.get_model_name(),
      "timestamp": datetime.now(
         timezone.utc
      ).isoformat(),
   }

   try:

      metric.measure(test_case)

      if metric.score is None:
         raise RuntimeError(
               "Metric returned no score."
         )

      record.update({
         "status": "completed",
         "score": float(metric.score),
         "reason": metric.reason,
         "threshold": metric.threshold,
         "success": metric.is_successful(),
         "error": None,
      })

   except Exception as exc:

      record.update({
         "status": "failed",
         "score": None,
         "reason": None,
         "success": False,
         "error": (
               f"{type(exc).__name__}: {exc}"
         ),
      })

   usage_after = judge.usage_summary()

   record["usage"] = {
      key: usage_after[key] - usage_before[key]
      for key in usage_after
   }

   record["evaluation_latency_ms"] = (
      perf_counter() - started
   ) * 1000

   return record


def build_report(
   rows,
   metric_names,
   checkpoint,
   config,
   judge,
):

   question_ids = {
      row["question_id"]
      for row in rows
   }

   records = [
      record
      for record in checkpoint.get_records()
      if record["question_id"] in question_ids
      and record["metric"] in metric_names
   ]

   summary = {}

   for name in metric_names:

      completed = [
         record
         for record in records
         if record["metric"] == name
         and record["status"] == "completed"
      ]

      failed = [
         record
         for record in records
         if record["metric"] == name
         and record["status"] == "failed"
      ]

      scores = [
         record["score"]
         for record in completed
      ]

      summary[name] = {
         "mean_score": (
               mean(scores) if scores else None
         ),
         "completed": len(completed),
         "failed": len(failed),
         "pending": (
               len(rows)
               - len(completed)
               - len(failed)
         ),
         "pass_rate": (
               sum(
                  record["success"]
                  for record in completed
               ) / len(completed)
               if completed else None
         ),
      }

   return {
      "config": config,
      "questions": len(rows),
      "expected_evaluations": (
         len(rows) * len(metric_names)
      ),
      "summary": summary,
      "current_run_usage": judge.usage_summary(),
      "latest_record_usage": {
         key: sum(
               record["usage"][key]
               for record in records
         )
         for key in judge.usage_summary()
      },
      "results": records,
   }


def run(args):

   rows = load_results(args.input)

   if args.limit is not None:
      rows = rows[:args.limit]

   judge = GroqJudge()

   config = {
      "input_hash": file_hash(args.input),
      "judge_model": judge.get_model_name(),
      "reasoning_effort": judge.reasoning_effort,
      "include_reason": False,
      "request_interval": judge.request_interval,
      "top_k": args.top_k,
      "threshold": THRESHOLD,
      "deepeval_version": version("deepeval"),
      "evaluator_version": 1,
      "judge_code_hash": file_hash(
         Path(__file__).resolve().parents[1]
         / "judge.py"
      ),
      "evaluator_code_hash": file_hash(
         Path(__file__).resolve()
      ),
   }

   checkpoint = EvaluationCheckpoint(
      path=args.checkpoint,
      fingerprint=create_fingerprint(config),
   )

   total = len(rows) * len(args.metrics)

   processed = 0
   stopped = False

   print(f"Judge: {judge.get_model_name()}")
   print(f"Questions: {len(rows)}")
   print(f"Top K: {args.top_k}")
   print(f"Metric evaluations: {total}")

   try:

      for row in rows:

         test_case = build_test_case(
               row,
               args.top_k,
         )

         for metric_name in args.metrics:

               processed += 1

               question_id = row["question_id"]

               if checkpoint.is_completed(
                  question_id,
                  metric_name,
               ):

                  print(
                     f"[{processed}/{total}] "
                     f"{question_id} "
                     f"{metric_name}: SKIPPED"
                  )

                  continue

               print(
                  f"[{processed}/{total}] "
                  f"{question_id} {metric_name}"
               )

               record = evaluate_metric(
                  metric_name,
                  test_case,
                  row,
                  judge,
                  args.top_k,
               )

               checkpoint.save(record)

               if record["status"] == "completed":

                  print(
                     f"Score: {record['score']:.4f}"
                  )

               else:

                  print(
                     f"ERROR: {record['error']}"
                  )

                  if not args.continue_on_error:
                     stopped = True
                     break

         if stopped:
               break

   except KeyboardInterrupt:

      stopped = True
      print("\nEvaluation interrupted.")

   finally:

      report = build_report(
         rows,
         args.metrics,
         checkpoint,
         config,
         judge,
      )

      args.output.parent.mkdir(
         parents=True,
         exist_ok=True,
      )

      temp_path = args.output.with_suffix(".tmp")

      temp_path.write_text(
         json.dumps(
               report,
               indent=2,
               ensure_ascii=False,
         ),
         encoding="utf-8",
      )

      temp_path.replace(args.output)

      print("\nSEMANTIC RETRIEVAL SUMMARY")
      print("=" * 50)

      for name, stats in report["summary"].items():

         score = stats["mean_score"]

         score_text = (
               f"{score:.4f}"
               if score is not None
               else "N/A"
         )

         print(
               f"{name:<25} {score_text} "
               f"({stats['completed']}/{len(rows)})"
         )

      print("\nCurrent run usage:")

      print(
         json.dumps(
               judge.usage_summary(),
               indent=2,
         )
      )

      print(f"\nReport: {args.output}")
      print(f"Checkpoint: {args.checkpoint}")

   incomplete = any(
      stats["completed"] != len(rows)
      for stats in report["summary"].values()
   )

   if stopped or incomplete:
      raise SystemExit(1)


def main():

   logging.basicConfig(level=logging.INFO)

   parser = argparse.ArgumentParser()

   parser.add_argument(
      "--input",
      type=Path,
      default=REPORTS_DIR / "retrieval_results.jsonl",
   )

   parser.add_argument(
      "--output",
      type=Path,
      default=REPORTS_DIR / "semantic_metrics.json",
   )

   parser.add_argument(
      "--checkpoint",
      type=Path,
      default=REPORTS_DIR / "semantic_checkpoint.jsonl",
   )

   parser.add_argument(
      "--limit",
      type=int,
      default=None,
   )

   parser.add_argument(
      "--top-k",
      type=int,
      default=5,
   )

   parser.add_argument(
      "--metrics",
      nargs="+",
      choices=list(METRIC_CLASSES),
      default=list(METRIC_CLASSES),
   )

   parser.add_argument(
      "--continue-on-error",
      action="store_true",
   )

   args = parser.parse_args()

   if args.limit is not None and args.limit < 1:
      parser.error("--limit must be positive.")

   if args.top_k < 1:
      parser.error("--top-k must be positive.")

   if len(args.metrics) != len(set(args.metrics)):
      parser.error("Duplicate metrics.")

   run(args)


if __name__ == "__main__":
   main()
