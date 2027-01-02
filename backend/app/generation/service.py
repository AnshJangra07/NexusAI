import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.app.core.exceptions import (
    AppError,
    GenerationError,
    LLMProviderError,
)
from backend.app.core.logging import get_logger
from backend.app.generation.prompts import (
    GROUNDING_SYSTEM_PROMPT,
    build_grounded_user_prompt,
)
from backend.app.llms.chains import structured_chain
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


class AnswerBlock(BaseModel):
    """A claim or short answer point with its own source IDs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    text: str
    citations: list[str]


class GenerationResponse(BaseModel):
    """Wire contract for the model, not the public REST response."""

    model_config = ConfigDict(extra="forbid", strict=True)

    status: AnswerStatus
    blocks: list[AnswerBlock]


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
        self.chain = structured_chain(
            llm_provider, GROUNDING_SYSTEM_PROMPT, GenerationResponse, "grounded_answer"
        )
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

        response = await self._generate_response(user_prompt, retrieval_result, selected_chunks)

        # An abstention is an explicit model decision, not a fallback for a
        # malformed answer or missing citations. Never expose model text as
        # uncited factual content in the abstention branch.
        if response.status == "insufficient_evidence":
            if response.blocks:
                raise GenerationError(
                    message="An insufficient-evidence response must have empty blocks."
                )
            return self._abstain(retrieval_result.query, selected_chunks)

        available_sources = {chunk.citation_id: chunk for chunk in selected_chunks}
        answer, citation_ids = self._render_blocks(response.blocks, available_sources)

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

    @classmethod
    def _render_blocks(
        cls, blocks: list[AnswerBlock], available_sources: dict[str, RetrievedChunk]
    ) -> tuple[str, list[str]]:
        """Validate source IDs and render citations exactly once per answer block."""
        if not blocks:
            raise GenerationError(message="The language model returned no answer blocks.")

        rendered: list[str] = []
        citation_ids: list[str] = []
        for block in blocks:
            text = " ".join(cls._normalize_answer(block.text).splitlines())
            if CITATION_GROUP_PATTERN.search(text):
                raise GenerationError(message="Answer block text must not contain inline citations.")
            if not block.citations:
                raise GenerationError(
                    message="The language model returned an answer block without source citations."
                )
            if len(block.citations) != len(set(block.citations)):
                raise GenerationError(message="The language model returned duplicate block citations.")
            invalid = sorted(set(block.citations) - available_sources.keys())
            if invalid:
                raise GenerationError(
                    message="The language model returned one or more unsupported citations.",
                    details={"invalid_citations": invalid,
                             "available_citations": sorted(available_sources)},
                )
            citation_ids.extend(block.citations)
            rendered.append(f"{text} " + " ".join(f"[{cid}]" for cid in block.citations))

        return "\n\n".join(rendered), list(dict.fromkeys(citation_ids))

    async def _generate_response(
        self, user_prompt: str, retrieval_result: RetrievalResult,
        selected_chunks: tuple[RetrievedChunk, ...],
    ) -> GenerationResponse:
        # Retry only malformed structured responses, not arbitrary HTTP 400s
        # or provider outages. At this layer eval pacing counts both calls.
        for attempt in range(2):
            try:
                return await self.chain.ainvoke({"user_prompt": user_prompt})
            except LLMProviderError as exc:
                if not (
                    exc.details.get("provider") == "groq"
                    and exc.details.get("status_code") == 400
                    and exc.details.get("provider_error_code") == "json_validate_failed"
                ):
                    raise
            except (ValidationError, TypeError, ValueError):
                pass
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
                    details={"error_type": type(exc).__name__,
                             "source_count": len(selected_chunks)}
                ) from None

            if attempt == 0:
                logger.warning("grounded_answer_structured_output_retry")

        raise GenerationError(
            message="The language model returned an invalid structured answer after retry."
        )
