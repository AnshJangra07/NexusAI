
import asyncio
import json
import hashlib

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

from evals.config import (
   build_read_only_retrieval_service,
)
from evals.dataset import load_retrieval_dataset

from backend.app.retrieval.service import (
   RetrievalService,
)


REPORTS_DIR = (
   Path(__file__).resolve().parents[1] / "reports"
)

K_VALUES = [1, 3, 5, 10, 15, 20, 30, 40, 50]

MAX_K = max(K_VALUES)


def calculate_metrics(gold_ids, retrieved_ids, k):

   relevant = set(gold_ids)

   retrieved = retrieved_ids[:k]

   matched = relevant.intersection(retrieved)

   first_rank = next(
      (
         rank
         for rank, doc_id in enumerate(
               retrieved, start=1
         )
         if doc_id in relevant
      ),
      None,
   )

   return {
      "recall": len(matched) / len(relevant),
      "hit": int(bool(matched)),
      "mrr": (
         1 / first_rank if first_rank else 0.0
      ),
      "full_coverage": int(
         matched == relevant
      ),
      "unique_documents": len(set(retrieved)),
   }


def summarize(rows):

   summary = {}

   for k in K_VALUES:

      key = str(k)

      summary[key] = {
         metric: mean(
               row["metrics"][key][metric]
               for row in rows
         )
         for metric in (
               "recall",
               "hit",
               "mrr",
               "full_coverage",
               "unique_documents",
         )
      }

   return summary


def save_json(path, data):

   path.parent.mkdir(
      parents=True,
      exist_ok=True,
   )

   temp_path = path.with_suffix(".tmp")

   temp_path.write_text(
      json.dumps(
         data,
         indent=2,
         ensure_ascii=False,
      ),
      encoding="utf-8",
   )

   temp_path.replace(path)


async def run():

   questions = load_retrieval_dataset()

   if not questions:
      raise ValueError("Empty retrieval dataset")

   baseline_service = (
      build_read_only_retrieval_service()
   )

   # Reuse the existing vector store.
   # Only the evaluation retrieval limit changes.
   service = RetrievalService(
      vector_store=baseline_service.vector_store,
      default_k=MAX_K,
      max_k=MAX_K,
   )

   results = []

   for index, question in enumerate(
      questions, start=1
   ):

      print(
         f"[{index}/{len(questions)}] "
         f"{question.question_id}"
      )

      started = perf_counter()

      result = await service.retrieve(
         query=question.question,
         k=MAX_K,
      )

      latency_ms = (
         perf_counter() - started
      ) * 1000

      chunks = [
         {
               "rank": chunk.rank,
               "document_id": chunk.document_id,
               "chunk_id": chunk.chunk_id,
               "content": chunk.content,
         }
         for chunk in result.chunks
      ]

      retrieved_ids = [
         chunk["document_id"]
         for chunk in chunks
      ]

      gold_ids = list(
         question.relevant_document_ids
      )

      metrics = {
         str(k): calculate_metrics(
               gold_ids,
               retrieved_ids,
               k,
         )
         for k in K_VALUES
      }

      results.append({
         "question_id": question.question_id,
         "question_type": question.question_type,
         "question": question.question,
         "expected_answer": question.expected_answer,
         "relevant_document_ids": gold_ids,
         "retrieved_chunks": chunks,
         "latency_ms": latency_ms,
         "metrics": metrics,
      })

   groups = defaultdict(list)

   for row in results:

      groups[row["question_type"]].append(row)

   summary = summarize(results)

   dataset_path = (
      REPORTS_DIR.parent
      / "data"
      / "questions.jsonl"
   )

   report = {
      "experiment": "dense-v1-candidate-pool",
      "timestamp": datetime.now(
         timezone.utc
      ).isoformat(),
      "questions": len(results),
      "dataset_hash": hashlib.sha256(
         dataset_path.read_bytes()
      ).hexdigest(),
      "max_k": MAX_K,
      "summary": summary,
      "mean_latency_ms_at_max_k": mean(
         row["latency_ms"] for row in results
      ),
      "by_question_type": {
         name: summarize(rows)
         for name, rows in sorted(groups.items())
      },
      "results": results,
   }

   output_path = (
      REPORTS_DIR / "candidate_pool_v1.json"
   )

   save_json(output_path, report)

   print("\nCANDIDATE POOL EVALUATION")
   print("=" * 75)

   print(
      f"{'K':<6}"
      f"{'Recall':>12}"
      f"{'Hit Rate':>12}"
      f"{'MRR':>12}"
      f"{'Full Cover':>12}"
      f"{'Unique Docs':>14}"
   )

   for k in K_VALUES:

      stats = summary[str(k)]

      print(
         f"{k:<6}"
         f"{stats['recall']:>12.4f}"
         f"{stats['hit']:>12.4f}"
         f"{stats['mrr']:>12.4f}"
         f"{stats['full_coverage']:>12.4f}"
         f"{stats['unique_documents']:>14.2f}"
      )

   print("\nQUESTION TYPE ANALYSIS")
   print("=" * 75)

   print(
      f"{'Type':<30}"
      f"{'R@10':>10}"
      f"{'R@20':>10}"
      f"{'R@50':>10}"
   )

   for name, stats in report[
      "by_question_type"
   ].items():

      print(
         f"{name:<30}"
         f"{stats['10']['recall']:>10.4f}"
         f"{stats['20']['recall']:>10.4f}"
         f"{stats['50']['recall']:>10.4f}"
      )

   print(
      "\nMean latency at K=50:",
      round(report["mean_latency_ms_at_max_k"], 2),
      "ms",
   )

   print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
   asyncio.run(run())
