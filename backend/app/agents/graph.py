from langgraph.graph import END, START, StateGraph

from backend.app.agents.query_analyzer import (
   QueryAnalysis,
   QueryAnalyzer,
)
from backend.app.agents.state import AgentState, RAGInput
from backend.app.generation import GroundedAnswerService
from backend.app.retrieval import RetrievalService
from backend.app.agents.query_decomposer import QueryDecomposer
from backend.app.agents.evidence_checker import EvidenceChecker
from backend.app.agents.query_refiner import QueryRefiner
from backend.app.agents.context_optimizer import ContextOptimizer
from backend.app.agents.answer_verifier import AnswerVerifier
from backend.app.core.exceptions import RetrievalError, VectorStoreError
from backend.app.core.logging import get_logger
from backend.app.retrieval import RetrievalResult

logger = get_logger(__name__)


def build_rag_graph(
   *,
   retrieval_service: RetrievalService,
   generation_service: GroundedAnswerService | None,
   query_analyzer: QueryAnalyzer | None = None,
   query_decomposer: QueryDecomposer | None = None,
   evidence_checker: EvidenceChecker | None = None,
   query_refiner: QueryRefiner | None = None,
   context_optimizer: ContextOptimizer | None = None,
   answer_verifier: AnswerVerifier | None = None,
):
   if answer_verifier is not None and generation_service is None:
      raise ValueError("Answer verification requires a generation service.")

   async def analyze_node(state: AgentState) -> dict:

      query, k = retrieval_service.validate_request(
         query=state["query"],
         k=state["k"],
      )

      if query_analyzer is None:
         analysis = QueryAnalysis(
               route="direct",
               source="disabled",
         )

      else:
         analysis = await query_analyzer.analyze(query)

      return {
         "query": query,
         "k": k,
         "query_analysis": analysis,
      }

   def route_query(state: AgentState) -> str:

      return state["query_analysis"].route

   async def plan_retrieval_node(state: AgentState) -> dict:

      if query_decomposer is None:

         return {
               "retrieval_queries": (state["query"],),
               "retrieval_plan_source": "disabled",
         }

      plan = await query_decomposer.decompose(
         state["query"]
      )

      return {
         "retrieval_queries": plan.queries,
         "retrieval_plan_source": plan.source,
      }

   async def retrieve_node(state: AgentState) -> dict:

      queries = state.get(
         "retrieval_queries",
         (state["query"],),
      )

      result = await retrieval_service.retrieve(
         query=state["query"],
         subqueries=queries[1:],
         k=state["k"],
         document_id=state["document_id"],
      )

      return {
         "retrieval_result": result,
         "retry_attempts": 0,
         "retry_status": (
            "disabled"
            if query_refiner is None
            else "not_needed"
            if result.has_context
            else "pending"
         ),
      }

   def route_after_retrieval(state: AgentState) -> str:
      if (
         query_refiner is not None
         and not state["retrieval_result"].has_context
         and state.get("retry_attempts", 0) == 0
      ):
         return "retry"

      return "continue"

   async def retry_retrieval_node(state: AgentState) -> dict:
      assert query_refiner is not None

      initial_result = state["retrieval_result"]
      refinement = await query_refiner.refine(initial_result)

      if refinement.query is None:
         return {
            "retry_refinement": refinement,
            "retry_status": "skipped",
         }

      existing_queries = {
         " ".join(query.split()).casefold()
         for query in state.get(
            "retrieval_queries",
            (state["query"],),
         )
      }

      if refinement.query.casefold() in existing_queries:
         return {
            "retry_refinement": refinement,
            "retry_status": "duplicate",
         }

      retry_queries = (
         state["query"],
         refinement.query,
      )
      updates = {
         "retry_refinement": refinement,
         "retry_queries": retry_queries,
         "retry_attempts": 1,
      }

      try:
         result = await retrieval_service.retrieve(
            query=state["query"],
            subqueries=(refinement.query,),
            k=state["k"],
            document_id=state["document_id"],
         )
      except (RetrievalError, VectorStoreError) as exc:
         logger.warning(
            "adaptive_retrieval_failed",
            error_type=type(exc).__name__,
         )
         return {
            **updates,
            "retry_status": "retrieval_error",
         }

      if not result.has_context:
         return {
            **updates,
            "retry_status": "still_empty",
         }

      return {
         **updates,
         "retrieval_result": result,
         "retry_status": "recovered",
      }

   async def optimize_context_node(state: AgentState) -> dict:
      assert context_optimizer is not None

      generation_limit = (
         generation_service.max_context_characters
         if generation_service is not None
         else None
      )
      optimization = context_optimizer.optimize(
         state["retrieval_result"],
         generation_limit=generation_limit,
      )

      return {
         "context_optimization": optimization,
      }

   def get_generation_context(state: AgentState) -> RetrievalResult:
      optimization = state.get("context_optimization")

      if optimization is not None:
         return optimization.result

      return state["retrieval_result"]

   async def assess_evidence_node(state: AgentState) -> dict:

      assert evidence_checker is not None

      assessment = await evidence_checker.assess(
         get_generation_context(state)
      )

      return {
         "evidence_assessment": assessment,
      }
   
   async def generate_node(state: AgentState) -> dict:

      result = await generation_service.generate(
         retrieval_result=get_generation_context(state),
      )

      return {
         "generated_answer": result,
      }


   async def verify_answer_node(state: AgentState) -> dict:
      assert answer_verifier is not None

      verification = await answer_verifier.verify(
         state["generated_answer"]
      )

      # Diagnostic only: keep generated_answer unchanged. A verifier failure
      # never turns an existing response into an automatic retry or refusal.
      return {"answer_verification": verification}


   builder = StateGraph(
      AgentState,
      input_schema=RAGInput,
   )

   builder.add_node("analyze", analyze_node)
   builder.add_node("plan_retrieval", plan_retrieval_node)
   builder.add_node("retrieve", retrieve_node)

   builder.add_edge(START, "analyze")

   builder.add_conditional_edges(
      "analyze",
      route_query,
      {
         "direct": "retrieve",
         "complex": "plan_retrieval",
      },
   )

   builder.add_edge("plan_retrieval", "retrieve")

   if evidence_checker is not None:
      builder.add_node(
         "assess_evidence",
         assess_evidence_node,
      )

   if generation_service is not None:
      builder.add_node(
         "generate",
         generate_node,
      )

   final_node = (
      "generate"
      if generation_service is not None
      else END
   )
   next_node = (
      "assess_evidence"
      if evidence_checker is not None
      else final_node
   )

   if context_optimizer is not None:
      builder.add_node(
         "optimize_context",
         optimize_context_node,
      )
      builder.add_edge(
         "optimize_context",
         next_node,
      )
      next_node = "optimize_context"

   if query_refiner is not None:
      builder.add_node(
         "retry_retrieval",
         retry_retrieval_node,
      )
      builder.add_conditional_edges(
         "retrieve",
         route_after_retrieval,
         {
            "retry": "retry_retrieval",
            "continue": next_node,
         },
      )
      builder.add_edge(
         "retry_retrieval",
         next_node,
      )
   else:
      builder.add_edge(
         "retrieve",
         next_node,
      )

   if evidence_checker is not None:
      builder.add_edge(
         "assess_evidence",
         final_node,
      )

   if generation_service is not None:
      if answer_verifier is not None:
         builder.add_node("verify_answer", verify_answer_node)
         builder.add_edge("generate", "verify_answer")
         builder.add_edge("verify_answer", END)
      else:
         builder.add_edge("generate", END)

   return builder.compile()