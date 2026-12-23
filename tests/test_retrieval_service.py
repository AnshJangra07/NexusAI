import pytest
from langchain_core.documents import Document

from backend.app.core.exceptions import InvalidQueryError
from backend.app.retrieval import RetrievalService


@pytest.mark.asyncio
async def test_retrieval_normalizes_query_and_builds_citations(
    in_memory_vector_store,
) -> None:
    in_memory_vector_store.add_documents(
        [
            Document(
                page_content="Blood pressure targets should be monitored.",
                metadata={
                    "document_id": "document-123",
                    "chunk_id": "chunk-001",
                    "filename": "guidelines.pdf",
                    "page_number": 22,
                },
            ),
            Document(
                page_content="Lifestyle advice includes a healthy diet.",
                metadata={
                    "document_id": "document-123",
                    "chunk_id": "chunk-002",
                    "source": "guidelines.pdf",
                    "page": 23,
                },
            ),
        ]
    )
    service = RetrievalService(
        vector_store=in_memory_vector_store,
        default_k=4,
        max_k=10,
    )

    result = await service.retrieve(
        query="  What treatment is recommended?  ",
        k=3,
        document_id="document-123",
    )

    assert result.query == "What treatment is recommended?"
    assert result.has_context is True
    assert [chunk.citation_id for chunk in result.chunks] == ["S1", "S2"]
    assert result.chunks[0].page_number == 22
    assert result.chunks[1].page_number == 23
    assert "[S1]" in result.context
    assert "[S2]" in result.context
    assert in_memory_vector_store.last_query == result.query
    assert in_memory_vector_store.last_k == 3
    assert in_memory_vector_store.last_document_id == "document-123"


@pytest.mark.asyncio
async def test_retrieval_rejects_empty_queries(in_memory_vector_store) -> None:
    service = RetrievalService(vector_store=in_memory_vector_store)

    with pytest.raises(InvalidQueryError):
        await service.retrieve(query="   ")


@pytest.mark.asyncio
async def test_retrieval_rejects_out_of_range_result_count(
    in_memory_vector_store,
) -> None:
    service = RetrievalService(
        vector_store=in_memory_vector_store,
        default_k=2,
        max_k=4,
    )

    with pytest.raises(InvalidQueryError):
        await service.retrieve(query="valid query", k=5)
