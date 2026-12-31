from time import perf_counter

from backend.app.agents.graph import build_rag_graph
from backend.app.agents.state import AgentState, RAGInput
from backend.app.generation import GroundedAnswerService
from backend.app.core.logging import get_logger
from backend.app.retrieval import RetrievalService
from backend.app.services.rag_query import RAGExecutionTrace, RAGQueryResult
from backend.app.agents.query_analyzer import QueryAnalyzer
from backend.app.agents.query_decomposer import QueryDecomposer
from backend.app.agents.evidence_checker import EvidenceChecker
from backend.app.agents.query_refiner import QueryRefiner
from backend.app.agents.context_optimizer import ContextOptimizer
from backend.app.agents.answer_verifier import AnswerVerifier


logger = get_logger(__name__)


class AgenticRAGService:
   """Execute a retrieval-grounded workflow using LangGraph."""

   def __init__(
      self,
      *,
      retrieval_service: RetrievalService,
      generation_service: GroundedAnswerService,
      query_analyzer: QueryAnalyzer | None = None,
      query_decomposer: QueryDecomposer | None = None,
      evidence_checker: EvidenceChecker | None = None,
      query_refiner: QueryRefiner | None = None,
      context_optimizer: ContextOptimizer | None = None,
      answer_verifier: AnswerVerifier | None = None,
   ) -> None:

      self.graph = build_rag_graph(
         retrieval_service=retrieval_service,
         generation_service=generation_service,
         query_analyzer=query_analyzer,
         query_decomposer=query_decomposer,
         evidence_checker=evidence_checker,
         query_refiner=query_refiner,
         context_optimizer=context_optimizer,
         answer_verifier=answer_verifier,
      )


   async def run_workflow(
      self,
      *,
      query: str,
      k: int | None = None,
      document_id: str | None = None,
   ) -> AgentState:
      """Return the graph state for internal diagnostics and evaluation."""
      started = perf_counter()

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
      analysis = final_state["query_analysis"]
      optimization = final_state.get("context_optimization")
      assessment = final_state.get("evidence_assessment")
      verification = final_state.get("answer_verification")

      logger.info(
         "agentic_rag_query_completed",
         query_length=len(retrieval_result.query),
         latency_ms=round((perf_counter() - started) * 1000, 2),
         route=analysis.route,
         route_source=analysis.source,
         plan_source=final_state.get("retrieval_plan_source"),
         planned_query_count=len(final_state.get("retrieval_queries", (retrieval_result.query,))),
         retry_attempts=final_state.get("retry_attempts", 0),
         retry_status=final_state.get("retry_status"),
         retrieved_chunk_count=len(retrieval_result.chunks),
         optimized_chunk_count=len(optimization.result.chunks) if optimization else None,
         optimized_characters=optimization.output_characters if optimization else None,
         evidence_status=assessment.status if assessment else "disabled",
         answer_verification_status=verification.status if verification else "disabled",
         answer_verification_source=verification.source if verification else None,
         grounded=generated_answer.grounded,
         citation_count=len(generated_answer.citations),
      )

      return final_state

   async def answer(
      self,
      *,
      query: str,
      k: int | None = None,
      document_id: str | None = None,
   ) -> RAGQueryResult:
      final_state = await self.run_workflow(
         query=query, k=k, document_id=document_id,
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
         execution_trace=RAGExecutionTrace(
            workflow="agentic",
            retrieved_chunks=retrieval_result.chunks,
            generation_context=generated_answer.generation_context,
            diagnostics={
               "answer_status": generated_answer.status,
               "route": final_state["query_analysis"].route,
               "route_source": final_state["query_analysis"].source,
               "plan_source": final_state.get("retrieval_plan_source"),
               "retrieval_queries": final_state.get("retrieval_queries", (retrieval_result.query,)),
               "retry_attempts": final_state.get("retry_attempts", 0),
               "retry_status": final_state.get("retry_status"),
               "verification_status": (
                  final_state["answer_verification"].status
                  if "answer_verification" in final_state else "disabled"
               ),
               "evidence_status": (
                  final_state["evidence_assessment"].status
                  if "evidence_assessment" in final_state else "disabled"
               ),
            },
         ),
      )