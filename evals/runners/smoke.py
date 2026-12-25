import argparse
import asyncio
import sys

from evals.config import build_read_only_retrieval_service


async def run_smoke_test(query: str):
   service = build_read_only_retrieval_service()

   result = await service.retrieve(
      query = query,
      k = 5
   )

   print("\n" + "=" * 70)
   print("RETRIEVAL SMOKE TEST")

   print(f"\nQuery: {result.query}")
   print(f"Retrieved chunks: {len(result.chunks)}")
   print(f"Has context: {result.has_context}")

   for chunk in result.chunks:
      print("\n" + "-" * 70)
      print(f"Rank: {chunk.rank}")
      print(f"Citation: {chunk.citation_id}")
      print(f"Chunk ID: {chunk.chunk_id}")
      print(f"Docuemnt DI: {chunk.document_id}")
      print(f"Filename: {chunk.filename}")
      print(f"Content:\n{chunk.content[:700]}")

   print("\n" + "=" * 70)

def main():
   if hasattr(sys.stdout, "reconfigure"):
      sys.stdout.reconfigure(errors="replace")

   parser = argparse.ArgumentParser(
      description="Run a read-only NexusAI retrieval smoke test"
   )

   parser.add_argument(
      "query",
      type=str,
      help = "Question to test retrieval with."
   )

   args = parser.parse_args()

   asyncio.run(run_smoke_test(args.query))

if __name__ == "__main__":
   main()