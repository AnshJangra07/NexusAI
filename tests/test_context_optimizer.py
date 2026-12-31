from backend.app.agents.context_optimizer import ContextOptimizer
from backend.app.retrieval import RetrievalResult, RetrievedChunk
from backend.app.retrieval.context import (
    build_source_context,
    format_source_chunk,
)


def make_chunk(
    rank: int,
    document_id: str,
    content: str,
) -> RetrievedChunk:
    return RetrievedChunk(
        citation_id=f"S{rank}",
        rank=rank,
        content=content,
        document_id=document_id,
        chunk_id=f"chunk-{rank}",
        filename="policy.txt",
        page_number=None,
        metadata={},
    )


def make_result(chunks: list[RetrievedChunk]) -> RetrievalResult:
    chunk_tuple = tuple(chunks)
    return RetrievalResult(
        query="Test question",
        chunks=chunk_tuple,
        context=build_source_context(chunk_tuple),
    )


def test_exact_duplicate_removed() -> None:
    result = make_result(
        [
            make_chunk(1, "doc-1", "Access expires after 30 days."),
            make_chunk(2, "doc-1", "Access expires after 30 days."),
            make_chunk(3, "doc-1", "Extensions require approval."),
        ]
    )

    report = ContextOptimizer().optimize(result)

    assert len(report.result.chunks) == 2
    assert report.duplicate_citations == ("S2",)
    assert tuple(
        chunk.citation_id
        for chunk in report.result.chunks
    ) == ("S1", "S3")
    assert len(result.chunks) == 3


def test_preserve_independent_documents() -> None:
    result = make_result(
        [
            make_chunk(1, "doc-1", "Approval required."),
            make_chunk(2, "doc-2", "Approval required."),
        ]
    )

    report = ContextOptimizer().optimize(result)

    assert len(report.result.chunks) == 2
    assert not report.duplicate_citations


def test_context_budget_respected() -> None:
    first = make_chunk(1, "doc-1", "A" * 100)
    second = make_chunk(2, "doc-1", "B" * 100)
    budget = len(format_source_chunk(first))
    result = make_result([first, second])

    report = ContextOptimizer(
        max_context_characters=budget,
    ).optimize(result)

    assert len(report.result.context) <= budget
    assert report.result.chunks == (first,)
    assert report.budget_excluded_citations == ("S2",)


def test_optimizer_skips_oversized_chunk() -> None:
    result = make_result(
        [
            make_chunk(1, "doc-1", "A" * 1000),
            make_chunk(2, "doc-1", "Short evidence"),
        ]
    )

    report = ContextOptimizer(
        max_context_characters=200,
    ).optimize(result)

    assert report.result.chunks == (result.chunks[1],)
    assert report.budget_excluded_citations == ("S1",)
    assert report.result.chunks[0].citation_id == "S2"
