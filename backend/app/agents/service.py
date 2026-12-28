from backend.app.agents.graph import build_rag_graph
from backend.app.agents.state import RAGInput
from backend.app.generation import GroundedAnswerService
from backend.app.retrieval import RetrievalService
from backend.app.services.rag_query import RAGQueryResult


class AgenticRAGService:
   """Execute a retrieval-grounded workflow using LangGraph."""

   def __init__(
      self,
      *,
      retrieval_service: RetrievalService,
      generation_service: GroundedAnswerService,
   ) -> None:

      self.graph = build_rag_graph(
         retrieval_service=retrieval_service,
         generation_service=generation_service,
      )

   async def answer(
      self,
      *,
      query: str,
      k: int | None = None,
      document_id: str | None = None,
   ) -> RAGQueryResult:

      initial_state: RAGInput = {
         "query": query,
         "k": k,
         "document_id": document_id,
      }

      final_state = await self.graph.ainvoke(
         initial_state,
      )

      retrieval_result = final_state["retrieval_result"]
      generated_answer = final_state["generated_answer"]

      return RAGQueryResult(
         query=retrieval_result.query,
         answer=generated_answer.answer,
         grounded=generated_answer.grounded,
         citations=generated_answer.citations,
         sources=generated_answer.sources,
         retrieved_chunk_count=len(
               retrieval_result.chunks
         ),
      )