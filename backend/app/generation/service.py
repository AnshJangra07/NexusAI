import asyncio
import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.app.core.exceptions import (
    AppError,
    GenerationError,
)
from backend.app.core.logging import get_logger
from backend.app.generation.prompts import (
    GROUNDING_SYSTEM_PROMPT,
    build_grounded_user_prompt,
)
from backend.app.retrieval import (
    RetrievalResult,
    RetrievedChunk,
)
from backend.app.retrieval.context import (
    build_source_context,
    format_source_chunk,
)

logger = get_logger(__name__)

CITATION_GROUP_PATTERN = re.compile(r"\[\s*((?:S\d+\s*,\s*)*S\d+)\s*\]")

CITATION_ID_PATTERN = re.compile(r"S\d+")


AnswerStatus = Literal["answered", "partial", "insufficient_evidence"]

ABSTENTION_MESSAGE = (
    "I do not have enough information in the indexed "
    "documents to answer this question."
)


class GenerationResponse(BaseModel):
    """Wire contract for the model, not the public REST response."""

    model_config = ConfigDict(extra="forbid", strict=True)

    status: AnswerStatus
    answer: str
    citations: list[str]


class LLMProviderProtocol(Protocol):
    """Structured generation operation required by the service."""

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: dict[str, Any],
    ) -> str:
        """Generate a JSON response; the service validates it locally."""


@dataclass(frozen=True, slots=True)
class GroundedAnswer:
    """Final answer and its validated source information."""

    query: str
    answer: str
    citations: tuple[str, ...]
    sources: tuple[RetrievedChunk, ...]
    grounded: bool
    # Exact source excerpts supplied to generation (including uncited ones).
    # Internal only, excluded from equality/repr and the public API schema.
    generation_context: tuple[RetrievedChunk, ...] = field(
        default=(), repr=False, compare=False
    )
    # Legacy manually created instances need not specify a status.
    # Every result from this service sets one explicitly.
    status: AnswerStatus | None = None

    @property
    def has_citations(self) -> bool:
        """Return whether the answer contains validated citations."""

        return bool(self.citations)


class GroundedAnswerService:
    """
    Generates an answer using only the retrieved document context.

    Responsibilities:
    - select context within a safe size limit
    - build the grounded prompt
    - call the configured LLM provider
    - validate model citations
    - return only the sources used by the answer
    """

    def __init__(
        self,
        *,
        llm_provider: LLMProviderProtocol,
        max_context_characters: int = 24_000,
    ) -> None:
        if max_context_characters < 1:
            raise ValueError("max_context_characters must be at least 1.")

        self.llm_provider = llm_provider
        self.max_context_characters = max_context_characters

    async def generate(
        self,
        *,
        retrieval_result: RetrievalResult,
    ) -> GroundedAnswer:
        """
        Generate and validate one citation-grounded answer.
        """

        if not retrieval_result.has_context:
            return self._abstain(retrieval_result.query, ())

        selected_chunks = self._select_chunks(retrieval_result.chunks)

        if not selected_chunks:
            return self._abstain(retrieval_result.query, ())

        context = self._build_context(selected_chunks)

        user_prompt = build_grounded_user_prompt(
            question=retrieval_result.query,
            context=context,
        )

        try:
            raw_answer = await asyncio.to_thread(
                self.llm_provider.generate_structured,
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                schema_name="grounded_answer",
                schema=GenerationResponse.model_json_schema(),
            )
        except AppError:
            raise
        except Exception as exc:
            logger.error(
                "grounded_answer_generation_failed",
                query_length=len(retrieval_result.query),
                source_count=len(selected_chunks),
                error_type=type(exc).__name__,
            )

            raise GenerationError(
                details={
                    "error_type": type(exc).__name__,
                    "source_count": len(selected_chunks),
                }
            ) from None

        try:
            response = GenerationResponse.model_validate_json(raw_answer)
        except (ValidationError, TypeError, ValueError):
            raise GenerationError(
                message="The language model returned an invalid structured answer."
            ) from None

        # An abstention is an explicit model decision, not a fallback for a
        # malformed answer or missing citations. Never expose model text as
        # uncited factual content in the abstention branch.
        if response.status == "insufficient_evidence":
            if response.answer.strip() or response.citations:
                raise GenerationError(
                    message="An insufficient-evidence response must have empty answer and citations."
                )
            return self._abstain(retrieval_result.query, selected_chunks)

        answer = self._normalize_answer(response.answer)
        citation_ids = self._extract_citations(answer)
        available_sources = {chunk.citation_id: chunk for chunk in selected_chunks}

        invalid_citations = sorted(
            (set(citation_ids) | set(response.citations)) - available_sources.keys()
        )
        if invalid_citations:
            raise GenerationError(
                message="The language model returned one or more unsupported citations.",
                details={
                    "invalid_citations": invalid_citations,
                    "available_citations": sorted(available_sources.keys()),
                },
            )

        if not citation_ids:
            raise GenerationError(
                message="The language model returned an answer without source citations.",
                details={"available_citations": sorted(available_sources.keys())},
            )

        if (
            len(response.citations) != len(set(response.citations))
            or set(response.citations) != set(citation_ids)
        ):
            raise GenerationError(
                message="The language model returned inconsistent inline and declared citations."
            )

        if response.status == "partial":
            # Explicitly show the limitation in the existing answer-only API
            # even if a model forgets to state its partial status in prose.
            answer += "\n\nThe available documents do not fully answer this question."

        used_sources = tuple(available_sources[citation_id] for citation_id in citation_ids)

        logger.info(
            "grounded_answer_generation_completed",
            query_length=len(retrieval_result.query),
            available_source_count=len(selected_chunks),
            used_source_count=len(used_sources),
            citation_count=len(citation_ids),
            answer_status=response.status,
        )

        return GroundedAnswer(
            query=retrieval_result.query,
            answer=answer,
            citations=tuple(citation_ids),
            sources=used_sources,
            grounded=True,
            generation_context=selected_chunks,
            status=response.status,
        )

    @staticmethod
    def _abstain(
        query: str, selected_chunks: tuple[RetrievedChunk, ...]
    ) -> GroundedAnswer:
        logger.info(
            "grounded_answer_abstained",
            query_length=len(query),
            available_source_count=len(selected_chunks),
        )
        return GroundedAnswer(
            query=query,
            answer=ABSTENTION_MESSAGE,
            citations=(),
            sources=(),
            grounded=False,
            generation_context=selected_chunks,
            status="insufficient_evidence",
        )

    def _select_chunks(
        self,
        chunks: tuple[RetrievedChunk, ...],
    ) -> tuple[RetrievedChunk, ...]:
        """
        Select complete source chunks without exceeding the context limit.
        """

        selected: list[RetrievedChunk] = []
        used_characters = 0

        for chunk in chunks:
            if not chunk.content.strip():
                continue

            block = self._format_chunk(chunk)
            separator = 2 if selected else 0
            required = len(block) + separator

            if used_characters + required <= self.max_context_characters:
                selected.append(chunk)
                used_characters += required
                continue

            if not selected:
                header_length = len(block) - len(chunk.content)
                available = self.max_context_characters - header_length

                if available > 0:
                    content = chunk.content[:available]
                    if content.strip():
                        selected.append(
                            replace(
                                chunk,
                                content=content,
                            )
                        )

            break

        return tuple(selected)

    @staticmethod
    def _format_chunk(chunk: RetrievedChunk) -> str:
        """Format one source chunk for the language-model prompt."""

        return format_source_chunk(chunk)

    def _build_context(
        self,
        chunks: tuple[RetrievedChunk, ...],
    ) -> str:
        """Build the final source context sent to the LLM."""

        return build_source_context(chunks)

    @staticmethod
    def _normalize_answer(answer: str) -> str:
        """Validate and normalize the generated answer."""

        if not isinstance(answer, str):
            raise GenerationError(message=("The language model returned a non-text response."))

        normalized_answer = answer.strip()

        if not normalized_answer:
            raise GenerationError(message=("The language model returned an empty response."))

        return normalized_answer

    @staticmethod
    def _extract_citations(answer: str) -> list[str]:
        """
        Extract individual and grouped citation IDs.

        Supported examples:
        [S1]
        [S1, S2]
        [S1, S2, S3]
        """

        citations: list[str] = []
        seen: set[str] = set()

        for citation_group in CITATION_GROUP_PATTERN.findall(answer):
            citation_ids = CITATION_ID_PATTERN.findall(citation_group)

            for citation_id in citation_ids:
                if citation_id in seen:
                    continue

                citations.append(citation_id)
                seen.add(citation_id)

        return citations
