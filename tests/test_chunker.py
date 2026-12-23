import pytest
from langchain_core.documents import Document

from backend.app.core.exceptions import DocumentChunkingError
from backend.app.ingestion.processors.chunker import DocumentChunker


def test_chunker_assigns_stable_metadata() -> None:
    source = [
        Document(
            page_content="Alpha sentence. Beta sentence. Gamma sentence.",
            metadata={"page_id": "page-1", "page_number": 1},
        )
    ]

    chunks = DocumentChunker(
        chunk_size=18,
        chunk_overlap=0,
    ).split(source)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 18 for chunk in chunks)
    assert all(chunk.metadata["chunk_id"] for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(1, len(chunks) + 1))
    assert all(chunk.metadata["chunk_length"] == len(chunk.page_content) for chunk in chunks)


def test_chunker_rejects_empty_input() -> None:
    with pytest.raises(DocumentChunkingError):
        DocumentChunker().split([])


def test_chunker_rejects_overlap_equal_to_chunk_size() -> None:
    with pytest.raises(DocumentChunkingError):
        DocumentChunker(chunk_size=10, chunk_overlap=10)
