"""Construct the same configured RAG orchestration for API and offline evaluation."""
from typing import Protocol

from backend.app.core.config import Settings, settings
from backend.app.core.exceptions import ConfigurationError
from backend.app.generation import GroundedAnswerService
from backend.app.llms.base import BaseLLMProvider
from backend.app.retrieval import RetrievalService
from backend.app.services.rag_query import RAGQueryResult, RAGQueryService


class RAGAnswerService(Protocol):
    async def answer(
        self, *, query: str, k: int | None = None, document_id: str | None = None
    ) -> RAGQueryResult:
        """Answer through the configured scoped pipeline."""


def get_rag_query_service(
    *,
    retrieval_service: RetrievalService,
    llm_provider: BaseLLMProvider,
    config: Settings | None = None,
) -> RAGAnswerService:
    """Use an already scoped retriever; never create or broaden its namespace."""
    config = settings if config is None else config
    generation = GroundedAnswerService(
        llm_provider=llm_provider,
        max_context_characters=config.rag_generation_max_context_characters,
    )
    if config.rag_workflow == "classic":
        return RAGQueryService(
            retrieval_service=retrieval_service,
            generation_service=generation,
        )

    # Keep the classic path independent of loading the graph. All node
    # providers reuse the request's existing shared LLM provider.
    from backend.app.agents import AgenticRAGService
    from backend.app.agents.answer_verifier import AnswerVerifier
    from backend.app.agents.context_optimizer import ContextOptimizer
    from backend.app.agents.evidence_checker import EvidenceChecker
    from backend.app.agents.query_analyzer import QueryAnalyzer
    from backend.app.agents.query_decomposer import QueryDecomposer
    from backend.app.agents.query_refiner import QueryRefiner

    routing = config.rag_agentic_query_routing_enabled
    if config.rag_workflow == "adaptive" and not routing:
        raise ConfigurationError("Adaptive RAG requires query routing.")
    return AgenticRAGService(
        workflow=config.rag_workflow,
        retrieval_service=retrieval_service,
        generation_service=generation,
        query_analyzer=QueryAnalyzer(llm_provider=llm_provider) if routing else None,
        query_decomposer=QueryDecomposer(llm_provider=llm_provider) if routing else None,
        context_optimizer=(
            ContextOptimizer(max_context_characters=config.rag_agentic_context_max_characters)
            if config.rag_agentic_context_optimizer_enabled else None
        ),
        query_refiner=(
            QueryRefiner(llm_provider=llm_provider)
            if config.rag_agentic_empty_retry_enabled else None
        ),
        evidence_checker=(
            EvidenceChecker(llm_provider=llm_provider)
            if config.rag_agentic_evidence_checker_enabled else None
        ),
        answer_verifier=(
            AnswerVerifier(llm_provider=llm_provider)
            if config.rag_agentic_answer_verifier_enabled else None
        ),
    )
