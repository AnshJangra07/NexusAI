import argparse
import asyncio
import json
import random

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.app.agents.evidence_checker import EvidenceChecker
from backend.app.core.config import settings
from backend.app.llms.factory import get_llm_provider
from backend.app.retrieval import RetrievalResult, RetrievedChunk

from evals.checkpoint import (
   EvaluationCheckpoint,
   create_fingerprint,
   file_hash,
)


ROOT = Path(__file__).resolve().parents[2]

METRIC = "evidence_sufficiency"

TOP_K = 10

MAX_INPUT_CHARACTERS = 24_000

def load_inputs(
   results_path: Path,
   reference_path: Path,
):

   reference = json.loads(
      reference_path.read_text(encoding="utf-8")
   )

   if reference["sha256"]["results"] != file_hash(results_path):

      raise ValueError(
         "Reference report does not match retrieval results."
      )

   if reference["scored"] != reference["total"]:

      raise ValueError(
         "A complete evidence reference report is required."
      )

   rows = {}

   with results_path.open(encoding="utf-8") as file:

      for line in file:

         if not line.strip():
               continue

         row = json.loads(line)

         question_id = row["question_id"]

         if question_id in rows:
               raise ValueError("Duplicate question ID.")

         rows[question_id] = row

   details = reference["details"]

   if set(rows) != set(details):

      raise ValueError(
         "Question IDs do not match the reference report."
      )

   return rows, details

def select_questions(
   details: dict,
   per_class: int,
   seed: int,
   full: bool,
) -> list[str]:

   complete = []
   incomplete = []

   for question_id, detail in sorted(details.items()):

      coverage = detail["metrics"]["FullEvidenceCoverage@10"]

      if coverage == 1:

         complete.append(question_id)

      elif coverage == 0:

         incomplete.append(question_id)

      else:

         raise ValueError(
               "Expected binary full evidence coverage."
         )

   if full:
      return sorted(details)

   rng = random.Random(seed)

   selected = (
      rng.sample(
         complete,
         min(per_class, len(complete)),
      )
      + rng.sample(
         incomplete,
         min(per_class, len(incomplete)),
      )
   )

   rng.shuffle(selected)

   return selected


def build_retrieval_result(row: dict) -> RetrievalResult:

   chunks = tuple(
      RetrievedChunk(
         citation_id=chunk["citation_id"],
         rank=chunk["rank"],
         content=chunk["content"],
         document_id=chunk["document_id"],
         chunk_id=chunk["chunk_id"],
         filename=chunk.get("filename"),
         page_number=chunk.get("page_number"),
         metadata=chunk.get("metadata", {}),
      )
      for chunk in row["retrieved_chunks"][:TOP_K]
   )

   context = "\n\n".join(
      f"[{chunk.citation_id}]\n{chunk.content}"
      for chunk in chunks
   )

   return RetrievalResult(
      query=" ".join(row["question"].split()),
      chunks=chunks,
      context=context,
   )

def summarize(records: list[dict]) -> dict:

   matrix = {
      "complete": {
         "sufficient": 0,
         "insufficient": 0,
         "unknown": 0,
      },
      "incomplete": {
         "sufficient": 0,
         "insufficient": 0,
         "unknown": 0,
      },
   }

   for record in records:

      expected = record["reference"]

      actual = record["assessment"]["status"]

      matrix[expected][actual] += 1

   correct = (
      matrix["complete"]["sufficient"]
      + matrix["incomplete"]["insufficient"]
   )

   unknown = (
      matrix["complete"]["unknown"]
      + matrix["incomplete"]["unknown"]
   )

   decided = len(records) - unknown

   incomplete_total = sum(
      matrix["incomplete"].values()
   )

   complete_total = sum(
      matrix["complete"].values()
   )

   return {
      "questions": len(records),
      "confusion_matrix": matrix,

      "agreement_on_decided": (
         correct / decided if decided else None
      ),

      "decision_coverage": (
         decided / len(records)
      ),

      "false_sufficiency_rate": (
         matrix["incomplete"]["sufficient"]
         / incomplete_total
         if incomplete_total else None
      ),

      "unnecessary_retry_rate": (
         matrix["complete"]["insufficient"]
         / complete_total
         if complete_total else None
      ),

      "unknown_count": unknown,

      "assessment_sources": dict(
         Counter(
               record["assessment"]["source"]
               for record in records
         )
      ),

      "mean_latency_ms": mean(
         record["latency_ms"]
         for record in records
      ),
   }


def build_fingerprint(
   results_path: Path,
   reference_path: Path,
) -> str:

   return create_fingerprint(
      {
         "results_hash": file_hash(results_path),
         "reference_hash": file_hash(reference_path),

         "checker_code_hash": file_hash(
               ROOT / "backend/app/agents/evidence_checker.py"
         ),

         "chain_code_hash": file_hash(ROOT / "backend/app/llms/chains.py"),
         "context_code_hash": file_hash(ROOT / "backend/app/retrieval/context.py"),
         "provider_code_hash": file_hash(
               ROOT / "backend/app/llms/groq_provider.py"
         ),

         "evaluator_code_hash": file_hash(
               Path(__file__)
         ),

         "llm_provider": settings.llm_provider,

         "llm_model": settings.groq_llm_model,

         "temperature": settings.groq_llm_temperature,

         "max_output_tokens": settings.groq_llm_max_output_tokens,

         "top_k": TOP_K,

         "max_input_characters": MAX_INPUT_CHARACTERS,
      }
   )

async def run(args):

   if settings.llm_provider != "groq":
      raise ValueError(
         "This evaluator is configured for Groq."
      )

   if len({
      path.resolve()
      for path in (
         args.results,
         args.reference,
         args.output,
         args.checkpoint,
      )
   }) != 4:

      raise ValueError(
         "Input, output and checkpoint paths must be distinct."
      )

   rows, details = load_inputs(
      args.results,
      args.reference,
   )

   selected = select_questions(
      details=details,
      per_class=args.per_class,
      seed=args.seed,
      full=args.full,
   )

   checkpoint = EvaluationCheckpoint(
      path=args.checkpoint,
      fingerprint=build_fingerprint(
         args.results,
         args.reference,
      ),
   )

   checker = EvidenceChecker(
      llm_provider=get_llm_provider(),
      max_input_characters=MAX_INPUT_CHARACTERS,
   )

   records = []

   previous_call = False

   for index, question_id in enumerate(selected, start=1):

      print(
         f"\n[{index}/{len(selected)}] "
         f"{question_id}"
      )

      if checkpoint.is_completed(question_id, METRIC):

         records.append(
               checkpoint.records[
                  (question_id, METRIC)
               ]["row"]
         )

         print("Loaded from checkpoint.")
         continue

      if previous_call:

         print(
               f"Waiting {args.pause_seconds} seconds..."
         )

         await asyncio.sleep(args.pause_seconds)

      row = rows[question_id]

      retrieval_result = build_retrieval_result(row)

      start = perf_counter()

      assessment = await checker.assess(
         retrieval_result
      )

      latency_ms = (
         perf_counter() - start
      ) * 1000

      previous_call = True

      coverage = details[question_id]["metrics"][
         "FullEvidenceCoverage@10"
      ]

      expected = (
         "complete" if coverage == 1
         else "incomplete"
      )

      record = {
         "question_id": question_id,
         "question_type": row["question_type"],
         "question": row["question"],
         "reference": expected,
         "assessment": asdict(assessment),
         "latency_ms": latency_ms,
      }

      checkpoint.save(
         {
               "question_id": question_id,
               "metric": METRIC,
               "status": "completed",
               "row": record,
         }
      )

      records.append(record)

      print("Reference:", expected)
      print("Assessment:", assessment.status)
      print("Source:", assessment.source)

      print(
         "Missing information:",
         assessment.missing_information,
      )

   report = {
      "model": settings.groq_llm_model,

      "sample_mode": (
         "full" if args.full else "balanced_pilot"
      ),

      "seed": args.seed,

      "label_status": (
         "AI-selected evidence anchors, "
         "pending independent review"
      ),

      "summary": summarize(records),

      "results": records,
   }

   args.output.parent.mkdir(
      parents=True,
      exist_ok=True,
   )

   temporary = args.output.with_suffix(".tmp")

   temporary.write_text(
      json.dumps(
         report,
         indent=2,
         ensure_ascii=False,
      ),
      encoding="utf-8",
   )

   temporary.replace(args.output)

   print("\nEVIDENCE CHECKER EVALUATION")
   print("=" * 60)

   print(
      json.dumps(
         report["summary"],
         indent=2,
      )
   )

   print("Report:", args.output)
   print("Checkpoint:", args.checkpoint)

def main():

   parser = argparse.ArgumentParser()

   parser.add_argument(
      "--results",
      type=Path,
      default=Path(
         "evals/reports/retrieval_v3b_results.jsonl"
      ),
   )

   parser.add_argument(
      "--reference",
      type=Path,
      default=Path(
         "evals/reports/evidence_v3b_full.json"
      ),
   )

   parser.add_argument(
      "--per-class",
      type=int,
      default=3,
   )

   parser.add_argument(
      "--seed",
      type=int,
      default=42,
   )

   parser.add_argument(
      "--full",
      action="store_true",
   )

   parser.add_argument(
      "--pause-seconds",
      type=float,
      default=60,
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

   if args.per_class < 1:
      parser.error("--per-class must be positive.")

   if args.pause_seconds < 0:
      parser.error("--pause-seconds cannot be negative.")

   asyncio.run(run(args))


if __name__ == "__main__":
   main()