import asyncio

from backend.app.agents.query_decomposer import QueryDecomposer
from backend.app.llms.factory import get_llm_provider


async def main():

   decomposer = QueryDecomposer(
      llm_provider=get_llm_provider(),
   )

   questions = [
      "Compare hosted and private security requirements.",

      "What are the pricing differences and deployment "
      "limitations of hosted and private models?",

      "Which team received the most action items "
      "across all incident postmortems?",
   ]

   for question in questions:

      plan = await decomposer.decompose(question)

      print("\n" + "=" * 60)
      print(f"Original question: {question}")
      print(f"Plan source: {plan.source}")

      for index, query in enumerate(plan.queries):
         print(f"Q{index}: {query}")


if __name__ == "__main__":
   asyncio.run(main())

# uv run --no-sync python -m evals.runners.test_query_decomposer