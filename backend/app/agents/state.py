from typing import Literal, NotRequired, TypedDict

from backend.app.agents.query_analyzer import QueryAnalysis
from backend.app.agents.answer_verifier import AnswerVerification
from backend.app.agents.context_optimizer import ContextOptimizationResult
from backend.app.agents.query_refiner import QueryRefinement
from backend.app.generation import GroundedAnswer
from backend.app.retrieval import RetrievalResult
from backend.app.agents.query_decomposer import PlanSource
from backend.app.agents.evidence_checker import EvidenceAssessment


RetryStatus = Literal[
   "disabled",
   "not_needed",
   "pending",
   "skipped",
   "duplicate",
   "recovered",
   "still_empty",
   "retrieval_error",
]


class RAGInput(TypedDict):

   query: str
   k: int | None
   document_id: str | None


class AgentState(RAGInput):

   query_analysis: NotRequired[QueryAnalysis]
   execution_path: NotRequired[Literal["classic", "agentic"]]
   retrieval_queries: NotRequired[tuple[str, ...]]
   retrieval_plan_source: NotRequired[PlanSource]
   retrieval_result: NotRequired[RetrievalResult]
   generated_answer: NotRequired[GroundedAnswer]
   evidence_assessment: NotRequired[EvidenceAssessment]
   retry_attempts: NotRequired[int]
   retry_status: NotRequired[RetryStatus]
   retry_refinement: NotRequired[QueryRefinement]
   retry_queries: NotRequired[tuple[str, ...]]
   context_optimization: NotRequired[ContextOptimizationResult]
   answer_verification: NotRequired[AnswerVerification]
