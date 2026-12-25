
import argparse
import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from sentence_transformers import CrossEncoder

from evals.retrieval.candidate_pool import (
   calculate_metrics,
   save_json,
)


REPORTS_DIR = (
   Path(__file__).resolve().parents[1] / "reports"
)

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

CANDIDATE_SIZES = [10, 20, 30, 40, 50]

FINAL_K_VALUES = [1, 3, 5, 10]


def rerank_candidates(
   model,
   question,
   chunks,
   batch_size=4,
):

   pairs = [
      (question, chunk["content"])
      for chunk in chunks
   ]

   if not pairs:
      return [], 0.0

   if torch.cuda.is_available():
      torch.cuda.synchronize()

   started = perf_counter()

   with torch.inference_mode():

      scores = model.predict(
         pairs,
         batch_size=batch_size,
         show_progress_bar=False,
      )

   if torch.cuda.is_available():
      torch.cuda.synchronize()

   latency_ms = (
      perf_counter() - started
   ) * 1000

   scored_chunks = []

   for chunk, score in zip(
      chunks, scores, strict=True
   ):

      scored_chunks.append({
         **chunk,
         "original_rank": chunk["rank"],
         "reranker_score": float(score),
      })

   return scored_chunks, latency_ms


def evaluate_candidate_size(
   row,
   scored_chunks,
   candidate_size,
):

   candidates = scored_chunks[:candidate_size]

   reranked = sorted(
      candidates,
      key=lambda chunk: chunk["reranker_score"],
      reverse=True,
   )

   reranked = [
      {**chunk, "rank": rank}
      for rank, chunk in enumerate(
         reranked, start=1
      )
   ]

   original_ids = [
      chunk["document_id"]
      for chunk in candidates
   ]

   reranked_ids = [
      chunk["document_id"]
      for chunk in reranked
   ]

   gold_ids = row["relevant_document_ids"]

   return {
      "candidate_size": candidate_size,

      "baseline": {
         str(k): calculate_metrics(
               gold_ids, original_ids, k
         )
         for k in FINAL_K_VALUES
      },

      "reranked": {
         str(k): calculate_metrics(
               gold_ids, reranked_ids, k
         )
         for k in FINAL_K_VALUES
      },

      "retrieved_chunks": reranked[:10],
   }


def summarize(results):

   summary = {}

   for candidate_size in CANDIDATE_SIZES:

      candidate_key = str(candidate_size)

      summary[candidate_key] = {}

      for k in FINAL_K_VALUES:

         k_key = str(k)

         summary[candidate_key][k_key] = {}

         for strategy in (
               "baseline", "reranked"
         ):

               summary[candidate_key][k_key][
                  strategy
               ] = {
                  metric: mean(
                     row["experiments"]
                     [candidate_key]
                     [strategy]
                     [k_key]
                     [metric]
                     for row in results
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


def print_summary(report):

   print("\nRERANKING EXPERIMENT")
   print("=" * 80)

   print(
      f"{'Candidates':<12}"
      f"{'Recall@5':>12}"
      f"{'Recall@10':>12}"
      f"{'Hit@5':>12}"
      f"{'MRR@10':>12}"
      f"{'Delta R@5':>12}"
   )

   for size in CANDIDATE_SIZES:

      stats = report["summary"][str(size)]

      r5 = stats["5"]["reranked"]
      r10 = stats["10"]["reranked"]

      baseline_r5 = (
         stats["5"]["baseline"]["recall"]
      )

      delta = r5["recall"] - baseline_r5

      print(
         f"{size:<12}"
         f"{r5['recall']:>12.4f}"
         f"{r10['recall']:>12.4f}"
         f"{r5['hit']:>12.4f}"
         f"{r10['mrr']:>12.4f}"
         f"{delta:>+12.4f}"
      )

   print(
      "\nMean reranking latency (50 candidates):",
      round(
         report["mean_reranking_latency_ms"],
         2,
      ),
      "ms",
   )


def run(args):

   source = json.loads(
      args.input.read_text(encoding="utf-8")
   )

   rows = source["results"]

   if args.limit is not None:
      rows = rows[:args.limit]

   if not rows:
      raise ValueError("Empty candidate dataset")

   for row in rows:

      if len(row["retrieved_chunks"]) < 50:

         raise ValueError(
               f"Insufficient candidates: "
               f"{row['question_id']}"
         )

   device = (
      "cuda"
      if torch.cuda.is_available()
      else "cpu"
   )

   if args.precision == "fp16" and device != "cuda":
      raise ValueError(
         "FP16 experiment requires CUDA."
      )

   model = CrossEncoder(
      args.model,
      device=device,
      max_length=args.max_length,
   )

   if args.precision == "fp16":
      model.model.half()
   else:
      model.model.float()

   model.model.eval()

   print("Model:", args.model)
   print("Device:", device)
   print(
      "Precision:",
      next(model.model.parameters()).dtype,
   )
   print("Batch size:", args.batch_size)
   print("Max length:", args.max_length)
   print("Questions:", len(rows))

   print("Warming up reranker...")

   warmup_pairs = [
      (
         rows[0]["question"],
         chunk["content"],
      )
      for chunk in rows[0]["retrieved_chunks"][
         :args.batch_size
      ]
   ]

   with torch.inference_mode():
      model.predict(
         warmup_pairs,
         batch_size=args.batch_size,
         show_progress_bar=False,
      )

   if device == "cuda":
      torch.cuda.synchronize()
      torch.cuda.reset_peak_memory_stats()

   results = []

   for index, row in enumerate(
      rows, start=1
   ):

      print(
         f"[{index}/{len(rows)}] "
         f"{row['question_id']}"
      )

      # Score the 50 candidates once.
      scored, latency_ms = rerank_candidates(
         model,
         row["question"],
         row["retrieved_chunks"][:50],
         batch_size=args.batch_size,
      )

      experiments = {
         str(size): evaluate_candidate_size(
               row,
               scored,
               size,
         )
         for size in CANDIDATE_SIZES
      }

      results.append({
         "question_id": row["question_id"],
         "question_type": row["question_type"],
         "question": row["question"],
         "expected_answer": row["expected_answer"],
         "relevant_document_ids": (
               row["relevant_document_ids"]
         ),
         "reranking_latency_ms": latency_ms,
         "experiments": experiments,
      })

   report = {
      "experiment": "dense-v1-cross-encoder-v1",
      "timestamp": datetime.now(
         timezone.utc
      ).isoformat(),
      "model": args.model,
      "device": device,
      "precision": args.precision,
      "max_length": args.max_length,
      "batch_size": args.batch_size,
      "peak_gpu_memory_allocated_mb": (
         torch.cuda.max_memory_allocated() / 1024**2
         if device == "cuda"
         else None
      ),
      "peak_gpu_memory_reserved_mb": (
         torch.cuda.max_memory_reserved() / 1024**2
         if device == "cuda"
         else None
      ),
      "questions": len(results),
      "candidate_sizes": CANDIDATE_SIZES,
      "source_hash": hashlib.sha256(
         args.input.read_bytes()
      ).hexdigest(),
      "dataset_hash": source["dataset_hash"],
      "mean_reranking_latency_ms": mean(
         row["reranking_latency_ms"]
         for row in results
      ),
      "summary": summarize(results),
      "results": results,
   }

   save_json(args.output, report)

   print_summary(report)

   print(f"\nReport saved to: {args.output}")


def main():

   parser = argparse.ArgumentParser()

   parser.add_argument(
      "--input",
      type=Path,
      default=(
         REPORTS_DIR / "candidate_pool_v1.json"
      ),
   )

   parser.add_argument(
      "--output",
      type=Path,
      default=(
         REPORTS_DIR / "reranking_v1.json"
      ),
   )

   parser.add_argument(
      "--limit",
      type=int,
      default=None,
   )

   parser.add_argument(
      "--precision",
      choices=["fp32", "fp16"],
      default="fp32",
   )

   parser.add_argument(
      "--batch-size",
      type=int,
      default=4,
   )

   parser.add_argument(
      "--max-length",
      type=int,
      default=1024,
   )

   parser.add_argument(
      "--model",
      type=str,
      default=MODEL_NAME,
   )

   args = parser.parse_args()

   if args.limit is not None and args.limit < 1:
      parser.error("--limit must be positive")

   if args.batch_size < 1:
      parser.error("--batch-size must be positive")

   if args.max_length < 1:
      parser.error("--max-length must be positive")

   run(args)


if __name__ == "__main__":
   main()
