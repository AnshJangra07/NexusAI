from typing import NotRequired, TypedDict

from backend.app.generation import GroundedAnswer
from backend.app.retrieval import RetrievalResult

class RAGInput(TypedDict):
   """Input required to execute a RAG workflow"""

   query : str
   k : int | None
   document_id : str | None
# ----Why TypedDict?
# It allows us to define the expected keys and their types while keeping state as a Python dictionary.
# ----Why NotRequired?
# When our graph starts, retrieval and generation haven't happened yet. These keys can be absent until their corresponding nodes execute.


class AgentState(RAGInput):
   """Shared state of the agentic RAG workflow."""

   retrieval_result : NotRequired[RetrievalResult]
   generated_answer : NotRequired[GroundedAnswer]
