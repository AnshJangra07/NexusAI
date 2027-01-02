from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.runnables import RunnableLambda

from backend.app.core.logging import get_logger
from backend.app.generation import GroundedAnswer, GroundedAnswerService
from backend.app.retrieval import (
    RetrievalResult,
    RetrievalService,
    RetrievedChunk,
)
from backend.app.services.rag_tracing import rag_trace

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RAGExecutionTrace:
    """Internal evaluation data; not serialized by the public API endpoint."""

    workflow: Literal["classic", "agentic", "adaptive"]
    retrieved_chunks: tuple[RetrievedChunk, ...]
    generation_context: tuple[RetrievedChunk, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RAGQueryResult:
    """Final output of one retrieval-grounded question."""

    query: str
    answer: str
    grounded: bool
    citations: tuple[str, ...]
    sources: tuple[RetrievedChunk, ...]
    retrieved_chunk_count: int
    execution_trace: RAGExecutionTrace | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def has_sources(self) -> bool:
        """Return whether the final answer used any sources."""

        return bool(self.sources)


def make_rag_result(
    retrieval: RetrievalResult,
    generation: GroundedAnswer,
    *,
    workflow: Literal["classic", "agentic", "adaptive"],
    diagnostics: dict[str, Any] | None = None,
) -> RAGQueryResult:
    """One REST/evaluation result mapping for both orchestration strategies."""
    return RAGQueryResult(
        query=retrieval.query,
        answer=generation.answer,
        grounded=generation.grounded,
        citations=generation.citations,
        sources=generation.sources,
        retrieved_chunk_count=len(retrieval.chunks),
        execution_trace=RAGExecutionTrace(
            workflow=workflow,
            retrieved_chunks=retrieval.chunks,
            generation_context=generation.generation_context,
            diagnostics={"answer_status": generation.status, **(diagnostics or {})},
        ),
    )


class RAGQueryService:
    """
    Orchestrates retrieval and grounded answer generation.

    The service:
    1. Retrieves relevant chunks from the scoped vector store.
    2. Sends the prepared context to the grounded generation service.
    3. Returns the final answer and validated source objects.
    """

    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        generation_service: GroundedAnswerService,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.generation_service = generation_service

        async def retrieve(request):
            return await self.retrieval_service.retrieve(**request)

        async def generate(result):
            return result, await self.generation_service.generate(retrieval_result=result)

        self.pipeline = (RunnableLambda(retrieve, name="retrieve")
                         | RunnableLambda(generate, name="generate"))

    async def answer(
        self,
        *,
        query: str,
        k: int | None = None,
        document_id: str | None = None,
    ) -> RAGQueryResult:
        """Answer one question using indexed document evidence."""

        async with rag_trace("classic_rag") as config:
            retrieval_result, generated_answer = await self.pipeline.ainvoke(
                {"query": query, "k": k, "document_id": document_id},
                config=config,
            )

        logger.info(
            "rag_query_completed",
            query_length=len(retrieval_result.query),
            retrieved_chunk_count=len(retrieval_result.chunks),
            used_source_count=len(generated_answer.sources),
            citation_count=len(generated_answer.citations),
            grounded=generated_answer.grounded,
            document_id=document_id,
        )

        return make_rag_result(retrieval_result, generated_answer, workflow="classic")
