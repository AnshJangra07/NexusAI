import re
import argparse
import hashlib
import json
import subprocess

from pathlib import Path

import mlflow

from mlflow.tracking import MlflowClient

from evals.tracking.config import (
   ROOT_DIR,
   get_experiment,
)


def file_hash(path: Path):

   return hashlib.sha256(
      path.read_bytes()
   ).hexdigest()


def git_commit():

   try:

      return subprocess.check_output(
         ["git", "rev-parse", "HEAD"],
         cwd=ROOT_DIR,
         text=True,
      ).strip()

   except (OSError, subprocess.SubprocessError):

      return "unknown"


def git_dirty():

   try:

      output = subprocess.check_output(
         ["git", "status", "--porcelain"],
         cwd=ROOT_DIR,
         text=True,
      )

      return bool(output.strip())

   except (OSError, subprocess.SubprocessError):

      return "unknown"


def load_report(path):

   return json.loads(
      path.read_text(encoding="utf-8")
   )


def log_numeric_metrics(values, prefix=""):

   for key, value in values.items():

      if (
         isinstance(value, (int, float))
         and not isinstance(value, bool)
      ):

         metric_name = f"{prefix}{key}"

         # Convert metric names to MLflow-compatible names.
         metric_name = re.sub(
               r"[^a-zA-Z0-9_\-./ ]",
               "_",
               metric_name,
         )

         mlflow.log_metric(
               metric_name,
               value,
         )


def log_retrieval(report):

   mlflow.log_param(
      "dataset",
      report.get("dataset", "unknown"),
   )

   mlflow.log_param(
      "questions_evaluated",
      report["questions_evaluated"],
   )

   log_numeric_metrics(
      report["metrics"]
   )

   log_numeric_metrics(
      report.get("latency_ms", {}),
      prefix="retrieval_latency_ms_",
   )

   mlflow.set_tag(
      "evaluation_status",
      "complete",
   )


def log_semantic(report):

   config = report["config"]

   mlflow.log_params(config)

   mlflow.log_param(
      "questions",
      report["questions"],
   )

   mlflow.log_param(
      "expected_evaluations",
      report["expected_evaluations"],
   )

   completed_total = 0

   for metric_name, stats in report[
      "summary"
   ].items():

      completed_total += stats["completed"]

      if stats["mean_score"] is not None:

         mlflow.log_metric(
               metric_name,
               stats["mean_score"],
         )

      log_numeric_metrics(
         stats,
         prefix=f"{metric_name}_",
      )

   expected = report["expected_evaluations"]

   mlflow.log_metric(
      "completed_evaluations",
      completed_total,
   )

   mlflow.log_metric(
      "evaluation_coverage",
      completed_total / expected
      if expected else 0,
   )

   log_numeric_metrics(
      report.get("latest_record_usage", {}),
      prefix="judge_",
   )

   log_numeric_metrics(
      report.get("current_run_usage", {}),
      prefix="current_run_",
   )

   mlflow.set_tag(
      "evaluation_status",
      "complete"
      if completed_total == expected
      else "partial",
   )


def find_existing_run(
   experiment_id,
   report_hash,
):

   client = MlflowClient()

   runs = client.search_runs(
      experiment_ids=[experiment_id],
      filter_string=(
         f"tags.report_hash = '{report_hash}'"
         " AND attributes.status = 'FINISHED'"
      ),
      max_results=1,
   )

   return runs[0] if runs else None


def log_run(args):

   report_path = args.report.resolve()

   report = load_report(report_path)

   report_hash = file_hash(report_path)

   if args.type == "evidence":
      from evals.tracking.evidence import prepare_evidence
      metrics, params, tags = prepare_evidence(report)
      for artifact in args.artifact:
         field = {"anchors.jsonl": "labels", "questions.jsonl": "dataset",
                  "answer_constraints.json": "constraints"}.get(artifact.name)
         if artifact.name.endswith("_results.jsonl"):
            field = "results"
         if field and file_hash(artifact) != report["sha256"][field]:
            raise ValueError(f"Report hash mismatch for {artifact.name}")

   experiment_id = get_experiment(
      "retrieval" if args.type == "evidence" else args.type
   )

   existing = find_existing_run(
      experiment_id,
      report_hash,
   )

   if existing is not None:

      print("Report already logged.")
      print("Run ID:", existing.info.run_id)

      return

   with mlflow.start_run(
      experiment_id=experiment_id,
      run_name=args.name,
   ) as run:

      mlflow.set_tags({
         "project": "NexusAI",
         "evaluation_type": args.type,
         "report_hash": report_hash,
         "git_commit_at_import": git_commit(),
         "git_dirty_at_import": str(git_dirty()),
         "description": args.description,
         "system_version": args.system_version,
      })

      if args.type == "retrieval":

         log_retrieval(report)

      elif args.type == "semantic":

         log_semantic(report)

      elif args.type == "evidence":
         mlflow.log_params(params)
         if args.source_run_id:
            tags["source_retrieval_run_id"] = args.source_run_id
         mlflow.set_tags(tags)
         log_numeric_metrics(metrics)

      mlflow.log_artifact(
         str(report_path),
         artifact_path="reports",
      )

      for artifact in args.artifact:

         mlflow.log_artifact(
               str(artifact.resolve()),
               artifact_path="supporting_artifacts",
         )

      print("Experiment logged successfully.")
      print("Run name:", args.name)
      print("Run ID:", run.info.run_id)


def main():

   parser = argparse.ArgumentParser()

   parser.add_argument(
      "--type",
      choices=["retrieval", "semantic", "evidence"],
      required=True,
   )

   parser.add_argument(
      "--name",
      required=True,
   )

   parser.add_argument(
      "--report",
      type=Path,
      required=True,
   )

   parser.add_argument(
      "--system-version",
      default="dense-v1",
   )

   parser.add_argument(
      "--description",
      default="",
   )

   parser.add_argument(
      "--artifact",
      type=Path,
      nargs="*",
      default=[],
   )

   parser.add_argument("--source-run-id", default=None)
   log_run(parser.parse_args())


if __name__ == "__main__":
   main()
