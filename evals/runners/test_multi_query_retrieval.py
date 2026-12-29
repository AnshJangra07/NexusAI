import asyncio
from time import perf_counter

from evals.config import build_read_only_retrieval_service


async def main():

   service = build_read_only_retrieval_service()

   query = "Compare hosted and private security requirements."

   subqueries = (
      "What are the security requirements for hosted deployments?",
      "What are the security requirements for private deployments?",
   )

   for name, queries in [
      ("V3B BASELINE", ()),
      ("MULTI-QUERY RETRIEVAL", subqueries),
   ]:

      start = perf_counter()

      result = await service.retrieve(
         query=query,
         subqueries=queries,
         k=10,
      )

      elapsed = perf_counter() - start

      print("\n" + "=" * 70)
      print(name)
      print(f"Latency: {elapsed:.2f} seconds")

      print(
         "Unique documents:",
         len({
               chunk.document_id
               for chunk in result.chunks
               if chunk.document_id
         }),
      )

      for chunk in result.chunks:

         print(
               f"\n[{chunk.citation_id}] "
               f"{chunk.filename}"
         )

         print(chunk.content[:250])


if __name__ == "__main__":
   asyncio.run(main())

# uv run --no-sync python -m evals.runners.test_multi_query_retrieval