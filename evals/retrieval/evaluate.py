
import argparse
import asyncio

from deepeval import evaluate
from deepeval.test_case import LLMTestCase

from evals.config import build_read_only_retrieval_service
from evals.dataset import load_retrieval_dataset
from evals.retrieval.metrics import RecallAtKMetric


TOP_K = 10


async def build_test_cases(
   limit: int | None = None,
) -> list[LLMTestCase]:

   questions = load_retrieval_dataset()

   if limit is not None:
      questions = questions[:limit]

   service = build_read_only_retrieval_service()

   test_cases = []

   for index, question in enumerate(questions, start=1):

      print(
         f"[{index}/{len(questions)}] "
         f"Retrieving: {question.question_id}"
      )

      result = await service.retrieve(
         query=question.question,
         k=TOP_K,
      )

      retrieved_document_ids = [
         chunk.document_id
         for chunk in result.chunks
      ]

      retrieved_chunk_ids = [
         chunk.chunk_id
         for chunk in result.chunks
      ]

      test_case = LLMTestCase(
         input=question.question,
         actual_output="",
         expected_output=question.expected_answer,

         retrieval_context=[
               chunk.content
               for chunk in result.chunks
         ],

         additional_metadata={
               "question_id": question.question_id,
               "question_type": question.question_type,

               "relevant_document_ids": list(
                  question.relevant_document_ids
               ),

               "retrieved_document_ids": (
                  retrieved_document_ids
               ),

               "retrieved_chunk_ids": (
                  retrieved_chunk_ids
               ),
         },
      )

      test_cases.append(test_case)

   return test_cases


def run_evaluation(limit: int | None = None):

   test_cases = asyncio.run(
      build_test_cases(limit=limit)
   )

   metrics = [
      RecallAtKMetric(k=5, threshold=0.7),
      RecallAtKMetric(k=10, threshold=0.7),
   ]

   results = evaluate(
      test_cases=test_cases,
      metrics=metrics,
   )

   print("\nMEAN RETRIEVAL SCORES")
   print("=" * 50)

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
               f"Incomplete results for {metric.__name__}: "
               f"{len(scores)}/{len(test_cases)}"
         )

      mean_score = sum(scores) / len(scores)

      print(
         f"{metric.__name__}: "
         f"{mean_score:.4f} "
         f"(n={len(scores)})"
      )

   return results


def main():

   parser = argparse.ArgumentParser(
      description="DeepEval retrieval evaluation"
   )

   parser.add_argument(
      "--limit",
      type=int,
      default=None,
      help="Maximum number of questions to evaluate.",
   )

   args = parser.parse_args()

   if args.limit is not None and args.limit < 1:
      parser.error("--limit must be positive.")

   run_evaluation(limit=args.limit)


if __name__ == "__main__":
   main()
