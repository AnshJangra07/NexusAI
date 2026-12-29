from unittest.mock import Mock, call

import pytest
from langchain_core.documents import Document

from backend.app.retrieval.fusion import reciprocal_rank_fusion
from backend.app.retrieval import RetrievalService


def make_document(
    chunk_id: str,
    document_id: str = "doc-1",
) -> Document:

    return Document(
        page_content=f"Content of chunk {chunk_id}",
        metadata={
            "document_id": document_id,
            "chunk_id": chunk_id,
        },
    )

def test_reciprocal_rank_fusion():

    a, b, c, d, e = [
        make_document(key)
        for key in ("a", "b", "c", "d", "e")
    ]

    result = reciprocal_rank_fusion(
        [
            [a, b, c],
            [b, d, c],
            [d, e, b],
        ]
    )

    assert [
        doc.metadata["chunk_id"]
        for doc in result
    ] == ["b", "d", "c", "a", "e"]

def test_duplicate_within_ranked_list():

    a = make_document("a")
    b = make_document("b")
    c = make_document("c")

    result = reciprocal_rank_fusion(
        [
            [a, a, a, b],
            [b, c],
        ]
    )

    assert len(result) == 3

    assert result[0].metadata["chunk_id"] == "b"

def test_chunk_identity_includes_document_id():

    first = make_document("chunk-1", "doc-1")
    second = make_document("chunk-1", "doc-2")

    result = reciprocal_rank_fusion(
        [
            [first],
            [second],
        ]
    )

    assert len(result) == 2

@pytest.mark.asyncio
async def test_multi_query_retrieval():

    a, b, c, d, e = [
        make_document(key)
        for key in ("a", "b", "c", "d", "e")
    ]

    vector_store = Mock()

    vector_store.similarity_search.side_effect = [
        [a, b, c],
        [b, d, c],
        [d, e, b],
    ]

    reranker = Mock()

    reranker.rerank.side_effect = (
        lambda query, documents: list(reversed(documents))
    )

    service = RetrievalService(
        vector_store=vector_store,
        reranker=reranker,
        reranker_candidate_k=3,
    )

    result = await service.retrieve(
        query="Compare deployments",
        subqueries=(
            "Hosted security",
            "Private security",
        ),
        k=2,
        document_id="doc-1",
    )

    assert vector_store.similarity_search.call_args_list == [
        call("Compare deployments", k=3, document_id="doc-1"),
        call("Hosted security", k=3, document_id="doc-1"),
        call("Private security", k=3, document_id="doc-1"),
    ]

    reranker.rerank.assert_called_once_with(
        "Compare deployments",
        [b, d, c],
    )

    assert result.query == "Compare deployments"

    assert [
        chunk.chunk_id
        for chunk in result.chunks
    ] == ["c", "d"]

    assert [
        chunk.citation_id
        for chunk in result.chunks
    ] == ["S1", "S2"]

    assert len(result.chunks) == 2

@pytest.mark.asyncio
async def test_duplicate_subqueries_skipped():

    vector_store = Mock()
    vector_store.similarity_search.return_value = []

    service = RetrievalService(
        vector_store=vector_store,
    )

    await service.retrieve(
        query="Original question",
        subqueries=(
            " original question ",
            "ORIGINAL QUESTION",
        ),
        k=5,
    )

    vector_store.similarity_search.assert_called_once_with(
        "Original question",
        k=5,
        document_id=None,
    )