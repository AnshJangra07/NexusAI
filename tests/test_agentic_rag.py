from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from backend.app.agents import AgenticRAGService
from backend.app.core.exceptions import InvalidQueryError
from backend.app.generation import GroundedAnswerService
from backend.app.retrieval import RetrievalService
from backend.app.services.rag_query import RAGQueryService


def build_services(documents):

    vector_store = Mock()

    vector_store.similarity_search.return_value = documents

    llm_provider = Mock()

    llm_provider.generate.return_value = (
        "Contractor access expires after 30 days. [S1]"
    )

    retrieval_service = RetrievalService(
        vector_store=vector_store,
    )

    generation_service = GroundedAnswerService(
        llm_provider=llm_provider,
    )

    return (
        retrieval_service,
        generation_service,
        vector_store,
        llm_provider,
    )


@pytest.mark.asyncio
async def test_agentic_matches_existing_rag():

    documents = [
        Document(
            page_content=(
                "Contractor access expires after 30 days."
            ),
            metadata={
                "document_id": "doc-1",
                "chunk_id": "chunk-1",
            },
        )
    ]

    retrieval, generation, store, _ = build_services(
        documents
    )

    existing = RAGQueryService(
        retrieval_service=retrieval,
        generation_service=generation,
    )

    agentic = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
    )

    kwargs = {
        "query": "When does contractor access expire?",
        "k": 5,
        "document_id": "doc-1",
    }

    expected = await existing.answer(**kwargs)
    actual = await agentic.answer(**kwargs)

    assert actual == expected

    store.similarity_search.assert_called_with(
        kwargs["query"],
        k=5,
        document_id="doc-1",
    )

    assert actual.grounded is True
    assert actual.citations == ("S1",)


@pytest.mark.asyncio
async def test_agentic_handles_empty_context():

    retrieval, generation, _, llm = build_services([])

    agentic = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
    )

    result = await agentic.answer(
        query="Unknown information",
    )

    assert result.grounded is False
    assert result.retrieved_chunk_count == 0
    assert result.citations == ()

    llm.generate.assert_not_called()


@pytest.mark.asyncio
async def test_agentic_rejects_invalid_query():

    retrieval, generation, store, _ = build_services([])

    agentic = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
    )

    with pytest.raises(InvalidQueryError):
        await agentic.answer(query="   ")

    store.similarity_search.assert_not_called()


# uv run --no-sync python -m pytest tests/test_agentic_rag.py -v