import pytest
from langchain_core.documents import Document

from backend.app.core.exceptions import DocumentMetadataError
from backend.app.ingestion.processors.metadata_builder import MetadataBuilder


def test_metadata_builder_enriches_chunk_ownership() -> None:
    chunk = Document(
        page_content="Sample chunk text.",
        metadata={
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "filename": "sample.pdf",
            "page_number": 2,
        },
    )

    prepared = MetadataBuilder().build(
        [chunk],
        user_id="user-1",
        collection_id="collection-1",
    )

    assert len(prepared) == 1
    metadata = prepared[0].metadata
    assert metadata["user_id"] == "user-1"
    assert metadata["collection_id"] == "collection-1"
    assert metadata["global_chunk_index"] == 1
    assert metadata["metadata_schema_version"] == "1.0"
    assert metadata["ingestion_id"]


def test_metadata_builder_rejects_missing_required_fields() -> None:
    with pytest.raises(DocumentMetadataError) as error:
        MetadataBuilder().build([Document(page_content="Missing metadata.", metadata={})])

    assert "document_id" in error.value.details["missing_fields"]


def test_metadata_builder_rejects_empty_chunks() -> None:
    with pytest.raises(DocumentMetadataError):
        MetadataBuilder().build([])
