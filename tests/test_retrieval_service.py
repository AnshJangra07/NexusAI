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


@pytest.mark.asyncio
async def test_reranking_uses_candidates_then_assigns_final_citations(
    in_memory_vector_store,
) -> None:
    class ReverseReranker:
        def rerank(self, query, documents):
            assert query == "query"
            assert [doc.metadata["chunk_id"] for doc in documents] == ["a", "b", "c"]
            return list(reversed(documents))

    in_memory_vector_store.add_documents(
        [
            Document(
                page_content=f"query {chunk_id}",
                metadata={"document_id": "allowed", "chunk_id": chunk_id},
            )
            for chunk_id in ("a", "b", "c")
        ]
        + [
            Document(
                page_content="query",
                metadata={"document_id": "other", "chunk_id": "outside"},
            )
        ]
    )

    service = RetrievalService(
        vector_store=in_memory_vector_store,
        default_k=2,
        max_k=20,
        reranker=ReverseReranker(),
        reranker_candidate_k=50,
    )
    result = await service.retrieve(query=" query ", document_id="allowed")

    assert in_memory_vector_store.last_k == 50
    assert in_memory_vector_store.last_document_id == "allowed"
    assert [chunk.chunk_id for chunk in result.chunks] == ["c", "b"]
    assert [chunk.rank for chunk in result.chunks] == [1, 2]
    assert [chunk.citation_id for chunk in result.chunks] == ["S1", "S2"]
    assert result.context.index("query c") < result.context.index("query b")


@pytest.mark.asyncio
async def test_reranking_skips_empty_results(in_memory_vector_store) -> None:
    class NoCallsReranker:
        def rerank(self, query, documents):
            pytest.fail("Empty result must not invoke the reranker.")

    service = RetrievalService(
        vector_store=in_memory_vector_store,
        reranker=NoCallsReranker(),
    )
    result = await service.retrieve(query="query")

    assert result.chunks == ()
    assert result.has_context is False


@pytest.mark.asyncio
async def test_reranker_failure_is_not_silently_hidden(in_memory_vector_store) -> None:
    from backend.app.core.exceptions import RetrievalError

    class FailingReranker:
        def rerank(self, query, documents):
            raise RuntimeError("Model unavailable.")

    in_memory_vector_store.add_documents(
        [Document(page_content="query a"), Document(page_content="query b")]
    )
    service = RetrievalService(
        vector_store=in_memory_vector_store,
        reranker=FailingReranker(),
    )

    with pytest.raises(RetrievalError):
        await service.retrieve(query="query")


def test_production_factory_reuses_lazy_model(monkeypatch, in_memory_vector_store) -> None:
    from backend.app.core.config import settings
    from backend.app.retrieval.factory import get_retrieval_service

    monkeypatch.setattr(settings, "retrieval_reranking_enabled", False)
    dense = get_retrieval_service(vector_store=in_memory_vector_store)
    assert dense.reranker is None

    monkeypatch.setattr(settings, "retrieval_reranking_enabled", True)
    monkeypatch.setattr(settings, "reranker_device", "cpu")
    monkeypatch.setattr(settings, "reranker_fp16", False)
    first = get_retrieval_service(vector_store=in_memory_vector_store)
    second = get_retrieval_service(vector_store=in_memory_vector_store)

    assert first.reranker is not None
    assert first.reranker is second.reranker
