
import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from evals.config import build_read_only_retrieval_service
from evals.dataset import load_retrieval_dataset


async def collect(limit: int | None, output: Path):

   questions = load_retrieval_dataset()

   if limit is not None:
      questions = questions[:limit]

   service = build_read_only_retrieval_service()

   output.parent.mkdir(parents=True, exist_ok=True)
   temp_path = output.with_suffix(".tmp")

   with temp_path.open("w", encoding="utf-8") as file:

      for index, question in enumerate(questions, start=1):

         print(
               f"[{index}/{len(questions)}] "
               f"{question.question_id}"
         )

         start = perf_counter()

         # Actual NexusAI production retrieval
         result = await service.retrieve(
               query=question.question,
               k=10,
         )

         latency_ms = (perf_counter() - start) * 1000

         row = {
               "question_id": question.question_id,
               "question_type": question.question_type,
               "question": question.question,
               "expected_answer": question.expected_answer,
               "answer_facts": list(question.answer_facts),
               "relevant_document_ids": list(
                  question.relevant_document_ids
               ),
               "top_k": 10,
               "latency_ms": latency_ms,
               "retrieved_chunks": [
                  {
                     "rank": chunk.rank,
                     "document_id": chunk.document_id,
                     "chunk_id": chunk.chunk_id,
                     "content": chunk.content,
                     "citation_id": chunk.citation_id,
                  }
                  for chunk in result.chunks
               ],
         }

         file.write(
               json.dumps(row, ensure_ascii=False) + "\n"
         )

   temp_path.replace(output)

   print(f"Collected {len(questions)} questions.")
   print(f"Results saved to: {output}")


def main():

   parser = argparse.ArgumentParser()

   parser.add_argument("--limit", type=int, default=None)

   parser.add_argument(
      "--output",
      type=Path,
      required=True,
   )

   args = parser.parse_args()

   if args.limit is not None and args.limit < 1:
      parser.error("--limit must be positive.")

   asyncio.run(collect(args.limit, args.output))


if __name__ == "__main__":
   main()
