import asyncio

from backend.app.agents.query_analyzer import QueryAnalyzer
from backend.app.llms.factory import get_llm_provider


async def main():

   analyzer = QueryAnalyzer(
      llm_provider=get_llm_provider(),
   )

   questions = [
      "How long is the certification valid?",
      "What is the incident escalation policy?",
      "What is the maximum API request size?",
      "Compare hosted and private security requirements.",
      "Which team received the most action items across all incident postmortems?",
      "How many release reports mention deployment failures?",
      "Which department had the highest number of security incidents?",
      "Identify common causes of failures across production incident reports.",
   ]

   for question in questions:

      result = await analyzer.analyze(question)

      print(f"\nQuestion: {question}")
      print(f"Route: {result.route}")
      print(f"Source: {result.source}")


if __name__ == "__main__":
   asyncio.run(main())


# uv run --no-sync python -m evals.runners.test_query_analyzer