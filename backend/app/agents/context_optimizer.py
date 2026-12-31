from dataclasses import dataclass

from backend.app.core.logging import get_logger
from backend.app.retrieval import RetrievalResult, RetrievedChunk
from backend.app.retrieval.context import (
    build_source_context,
    format_source_chunk,
)

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ContextOptimizationResult:
    result: RetrievalResult
    input_chunk_count: int
    input_characters: int
    output_characters: int
    duplicate_citations: tuple[str, ...]
    budget_excluded_citations: tuple[str, ...]
    empty_citations: tuple[str, ...]

    @property
    def reduction_ratio(self) -> float:
        if not self.input_characters:
            return 0.0

        return 1 - self.output_characters / self.input_characters


class ContextOptimizer:
    def __init__(
        self,
        *,
        max_context_characters: int = 16_000,
    ) -> None:
        if max_context_characters < 1:
            raise ValueError("Context budget must be positive.")

        self.max_context_characters = max_context_characters

    def optimize(
        self,
        retrieval_result: RetrievalResult,
        *,
        generation_limit: int | None = None,
    ) -> ContextOptimizationResult:
        budget = self.max_context_characters

        if generation_limit is not None:
            if generation_limit < 1:
                raise ValueError(
                    "Generation limit must be positive."
                )

            budget = min(budget, generation_limit)

        selected: list[RetrievedChunk] = []
        seen = set()
        duplicates = []
        excluded = []
        empty = []
        used_characters = 0

        for chunk in retrieval_result.chunks:
            normalized = " ".join(chunk.content.split())

            if not normalized:
                empty.append(chunk.citation_id)
                continue

            key = (
                chunk.document_id,
                chunk.page_number,
                normalized,
            )

            if chunk.document_id is not None and key in seen:
                duplicates.append(chunk.citation_id)
                continue

            block = format_source_chunk(chunk)
            separator_length = 2 if selected else 0
            required_characters = len(block) + separator_length

            if used_characters + required_characters > budget:
                excluded.append(chunk.citation_id)
                continue

            selected.append(chunk)
            seen.add(key)
            used_characters += required_characters

        selected_chunks = tuple(selected)
        context = build_source_context(selected_chunks)
        optimized_result = RetrievalResult(
            query=retrieval_result.query,
            chunks=selected_chunks,
            context=context,
        )

        report = ContextOptimizationResult(
            result=optimized_result,
            input_chunk_count=len(retrieval_result.chunks),
            input_characters=len(
                build_source_context(retrieval_result.chunks)
            ),
            output_characters=len(context),
            duplicate_citations=tuple(duplicates),
            budget_excluded_citations=tuple(excluded),
            empty_citations=tuple(empty),
        )

        logger.info(
            "context_optimization_completed",
            input_chunks=report.input_chunk_count,
            output_chunks=len(selected_chunks),
            input_characters=report.input_characters,
            output_characters=report.output_characters,
            duplicate_count=len(duplicates),
            budget_excluded_count=len(excluded),
            empty_count=len(empty),
        )

        return report
