from typing import NotRequired, TypedDict

from backend.app.agents.query_analyzer import QueryAnalysis
from backend.app.generation import GroundedAnswer
from backend.app.retrieval import RetrievalResult
from backend.app.agents.query_decomposer import PlanSource
from backend.app.agents.evidence_checker import EvidenceAssessment


class RAGInput(TypedDict):

   query: str
   k: int | None
   document_id: str | None


class AgentState(RAGInput):

   query_analysis: NotRequired[QueryAnalysis]
   retrieval_queries: NotRequired[tuple[str, ...]]
   retrieval_plan_source: NotRequired[PlanSource]
   retrieval_result: NotRequired[RetrievalResult]
   generated_answer: NotRequired[GroundedAnswer]
   evidence_assessment: NotRequired[EvidenceAssessment]