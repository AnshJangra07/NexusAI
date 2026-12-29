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


def build_rag_graph(
   *,
   retrieval_service: RetrievalService,
   generation_service: GroundedAnswerService | None,
   query_analyzer: QueryAnalyzer | None = None,
   query_decomposer: QueryDecomposer | None = None,
   evidence_checker: EvidenceChecker | None = None,
):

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
      }

   async def assess_evidence_node(state: AgentState) -> dict:

      assert evidence_checker is not None

      assessment = await evidence_checker.assess(
         state["retrieval_result"]
      )

      return {
         "evidence_assessment": assessment,
      }
   
   async def generate_node(state: AgentState) -> dict:

      result = await generation_service.generate(
         retrieval_result=state["retrieval_result"],
      )

      return {
         "generated_answer": result,
      }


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

   tail_node = "retrieve"

   if evidence_checker is not None:
      builder.add_node(
         "assess_evidence",
         assess_evidence_node,
      )
      builder.add_edge(
         "retrieve",
         "assess_evidence",
      )
      tail_node = "assess_evidence"

   if generation_service is not None:
      builder.add_node(
         "generate",
         generate_node,
      )
      builder.add_edge(
         tail_node,
         "generate",
      )
      builder.add_edge("generate", END)
   else:
      builder.add_edge(tail_node, END)

   return builder.compile()