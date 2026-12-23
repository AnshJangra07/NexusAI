import pytest

from backend.app.core.exceptions import GenerationError
from backend.app.generation import GroundedAnswerService
from backend.app.retrieval import (
    RetrievalResult,
    RetrievedChunk,
)


def build_retrieval_result() -> RetrievalResult:
    chunks = (
        RetrievedChunk(
            citation_id="S1",
            rank=1,
            content="Blood pressure should be managed toward recommended targets.",
            document_id="document-123",
            chunk_id="chunk-001",
            filename="guidelines.pdf",
            page_number=22,
            metadata={"document_id": "document-123", "chunk_id": "chunk-001"},
        ),
        RetrievedChunk(
            citation_id="S2",
            rank=2,
            content="Lifestyle advice includes healthy diet and physical activity.",
            document_id="document-123",
            chunk_id="chunk-002",
            filename="guidelines.pdf",
            page_number=23,
            metadata={"document_id": "document-123", "chunk_id": "chunk-002"},
        ),
    )
    context = "\n\n".join(f"[{chunk.citation_id}] {chunk.content}" for chunk in chunks)
    return RetrievalResult(
        query="What treatment is recommended?",
        chunks=chunks,
        context=context,
    )


class InvalidCitationLLMProvider:
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        return "The recommendation is in the source [S99]."


@pytest.mark.asyncio
async def test_generation_returns_supported_citations(fake_llm_provider) -> None:
    fake_llm_provider.answer = (
        "Blood-pressure care includes targets [S1] and lifestyle changes [S2]."
    )
    service = GroundedAnswerService(llm_provider=fake_llm_provider)

    result = await service.generate(retrieval_result=build_retrieval_result())

    assert result.grounded is True
    assert result.has_citations is True
    assert result.citations == ("S1", "S2")
    assert [source.citation_id for source in result.sources] == ["S1", "S2"]
    assert len(fake_llm_provider.calls) == 1


@pytest.mark.asyncio
async def test_generation_does_not_call_llm_without_context(
    fake_llm_provider,
) -> None:
    service = GroundedAnswerService(llm_provider=fake_llm_provider)
    empty_result = RetrievalResult(
        query="What is recommended?",
        chunks=(),
        context="",
    )

    result = await service.generate(retrieval_result=empty_result)

    assert result.grounded is False
    assert result.citations == ()
    assert result.sources == ()
    assert fake_llm_provider.calls == []


@pytest.mark.asyncio
async def test_generation_rejects_unknown_citations() -> None:
    service = GroundedAnswerService(llm_provider=InvalidCitationLLMProvider())

    with pytest.raises(GenerationError):
        await service.generate(retrieval_result=build_retrieval_result())
