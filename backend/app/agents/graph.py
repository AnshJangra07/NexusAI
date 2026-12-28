from langgraph.graph import END, START, StateGraph

from backend.app.agents.state import AgentState, RAGInput
from backend.app.generation import GroundedAnswerService
from backend.app.retrieval import RetrievalService


def build_rag_graph(
   *,
   retrieval_service: RetrievalService,
   generation_service: GroundedAnswerService,
):
   """Build the initial RAG workflow."""

   async def retrieve_node(state: AgentState) -> dict:
      """Retrieve context using the existing retrieval pipeline."""

      result = await retrieval_service.retrieve(
         query=state["query"],
         k=state["k"],
         document_id=state["document_id"],
      )

      return {
         "retrieval_result": result,
      }

   async def generate_node(state: AgentState) -> dict:
      """Generate an answer using the retrieved context."""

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

   builder.add_node("retrieve", retrieve_node)
   builder.add_node("generate", generate_node)

   builder.add_edge(START, "retrieve")
   builder.add_edge("retrieve", "generate")
   builder.add_edge("generate", END)

   return builder.compile()