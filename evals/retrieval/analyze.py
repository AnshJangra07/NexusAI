
import argparse
import json

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


REPORTS_DIR = (
   Path(__file__).resolve().parents[1] / "reports"
)


def load_results(path: Path):

   with path.open("r", encoding="utf-8") as file:

      return [
         json.loads(line)
         for line in file
         if line.strip()
      ]


def analyze_question(row):

   relevant_ids = set(
      row["relevant_document_ids"]
   )

   if not relevant_ids:
      raise ValueError(
         f"No gold documents: {row['question_id']}"
      )

   chunks = row["retrieved_chunks"]

   if row["top_k"] < 10:
      raise ValueError(
         "Analysis requires retrieval depth >= 10"
      )

   retrieved_ids = [
      chunk["document_id"]
      for chunk in chunks[:10]
   ]

   top_5 = set(retrieved_ids[:5])
   top_10 = set(retrieved_ids[:10])

   matched_5 = relevant_ids & top_5
   matched_10 = relevant_ids & top_10

   missing_5 = relevant_ids - top_5
   missing_10 = relevant_ids - top_10

   recall_5 = (
      len(matched_5) / len(relevant_ids)
   )

   recall_10 = (
      len(matched_10) / len(relevant_ids)
   )

   first_relevant_rank = next(
      (
         rank
         for rank, doc_id in enumerate(
               retrieved_ids, start=1
         )
         if doc_id in relevant_ids
      ),
      None,
   )

   duplicate_count = (
      len(retrieved_ids)
      - len(set(retrieved_ids))
   )

   duplicate_ratio = (
      duplicate_count / len(retrieved_ids)
      if retrieved_ids else 0.0
   )

   failure_types = []

   if not matched_10:

      failure_types.append("complete_miss")

   elif not matched_5:

      failure_types.append("ranking_failure")

   if 0 < recall_10 < 1:

      failure_types.append("partial_retrieval")

   if recall_5 < 1 and recall_10 == 1:

      failure_types.append(
         "full_coverage_only_at_k10"
      )

   if duplicate_count > 0:

      failure_types.append(
         "duplicate_documents"
      )

   if recall_5 == 1:

      failure_types.append(
         "complete_retrieval_at_k5"
      )

   return {
      "question_id": row["question_id"],
      "question_type": row["question_type"],
      "question": row["question"],
      "expected_answer": row["expected_answer"],

      "relevant_document_ids": sorted(
         relevant_ids
      ),

      "retrieved_document_ids": retrieved_ids,

      "gold_document_count": len(relevant_ids),

      "recall_at_5": recall_5,
      "recall_at_10": recall_10,

      "hit_at_5": int(bool(matched_5)),
      "hit_at_10": int(bool(matched_10)),

      "first_relevant_rank": first_relevant_rank,

      "mrr_at_10": (
         1 / first_relevant_rank
         if first_relevant_rank else 0.0
      ),

      "missing_at_5": sorted(missing_5),
      "missing_at_10": sorted(missing_10),

      "unique_retrieved_documents": len(top_10),

      "duplicate_count": duplicate_count,
      "duplicate_ratio": duplicate_ratio,

      "latency_ms": row["latency_ms"],

      "failure_types": failure_types,
   }


def summarize(results):

   if not results:
      raise ValueError("No results to summarize")

   failure_counts = Counter()

   for result in results:

      failure_counts.update(
         result["failure_types"]
      )

   return {
      "questions": len(results),

      "recall_at_5": mean(
         r["recall_at_5"] for r in results
      ),

      "recall_at_10": mean(
         r["recall_at_10"] for r in results
      ),

      "hit_at_5": mean(
         r["hit_at_5"] for r in results
      ),

      "hit_at_10": mean(
         r["hit_at_10"] for r in results
      ),

      "mrr_at_10": mean(
         r["mrr_at_10"] for r in results
      ),

      "mean_duplicate_ratio": mean(
         r["duplicate_ratio"] for r in results
      ),

      "mean_unique_documents_at_10": mean(
         r["unique_retrieved_documents"]
         for r in results
      ),

      "mean_latency_ms": mean(
         r["latency_ms"] for r in results
      ),

      "failure_counts": dict(failure_counts),
   }


def analyze_by_question_type(results):

   groups = defaultdict(list)

   for result in results:

      groups[result["question_type"]].append(
         result
      )

   return {
      question_type: summarize(group)
      for question_type, group
      in sorted(groups.items())
   }


def analyze_by_document_count(results):

   groups = {
      "single_document": [],
      "multi_document": [],
   }

   for result in results:

      group = (
         "single_document"
         if result["gold_document_count"] == 1
         else "multi_document"
      )

      groups[group].append(result)

   return {
      name: summarize(group)
      for name, group in groups.items()
      if group
   }


def print_report(report):

   summary = report["summary"]

   print("\nRETRIEVAL FAILURE ANALYSIS")
   print("=" * 65)

   for key, value in summary.items():

      if isinstance(value, float):
         print(f"{key:<35} {value:.4f}")

      elif isinstance(value, int):
         print(f"{key:<35} {value}")

   print("\nFAILURE COUNTS")
   print("=" * 65)

   for name, count in sorted(
      summary["failure_counts"].items()
   ):

      print(f"{name:<35} {count}")

   print("\nQUESTION TYPE ANALYSIS")
   print("=" * 65)

   print(
      f"{'Type':<28}"
      f"{'Count':>6}"
      f"{'R@5':>10}"
      f"{'R@10':>10}"
      f"{'MRR@10':>10}"
   )

   for name, stats in report[
      "by_question_type"
   ].items():

      print(
         f"{name:<28}"
         f"{stats['questions']:>6}"
         f"{stats['recall_at_5']:>10.4f}"
         f"{stats['recall_at_10']:>10.4f}"
         f"{stats['mrr_at_10']:>10.4f}"
      )

   print("\nDOCUMENT COUNT ANALYSIS")
   print("=" * 65)

   for name, stats in report[
      "by_document_count"
   ].items():

      print(
         f"{name:<25}"
         f"N={stats['questions']:<4}"
         f"R@5={stats['recall_at_5']:.4f}  "
         f"R@10={stats['recall_at_10']:.4f}"
      )

   print("\nCOMPLETE MISSES")
   print("=" * 65)

   for result in report["complete_misses"]:

      print(
         f"\n{result['question_id']} "
         f"[{result['question_type']}]"
      )

      print(result["question"])

   print("\nRANKING FAILURES")
   print("=" * 65)

   for result in report["ranking_failures"]:

      print(
         f"{result['question_id']} | "
         f"First relevant rank: "
         f"{result['first_relevant_rank']}"
      )


def main():

   parser = argparse.ArgumentParser()

   parser.add_argument(
      "--input",
      type=Path,
      default=(
         REPORTS_DIR / "retrieval_results.jsonl"
      ),
   )

   parser.add_argument(
      "--output",
      type=Path,
      default=(
         REPORTS_DIR / "retrieval_analysis.json"
      ),
   )

   args = parser.parse_args()

   rows = load_results(args.input)

   results = [
      analyze_question(row)
      for row in rows
   ]

   report = {
      "input": str(args.input),

      "summary": summarize(results),

      "by_question_type": (
         analyze_by_question_type(results)
      ),

      "by_document_count": (
         analyze_by_document_count(results)
      ),

      "complete_misses": [
         r for r in results
         if "complete_miss" in r["failure_types"]
      ],

      "ranking_failures": [
         r for r in results
         if "ranking_failure" in r["failure_types"]
      ],

      "partial_retrieval": [
         r for r in results
         if "partial_retrieval" in r["failure_types"]
      ],

      "results": results,
   }

   args.output.parent.mkdir(
      parents=True,
      exist_ok=True,
   )

   args.output.write_text(
      json.dumps(
         report,
         indent=2,
         ensure_ascii=False,
      ),
      encoding="utf-8",
   )

   print_report(report)

   print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
   main()
