from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from backend.app.core.exceptions import (
    DocumentIngestionError,
    DuplicateDocumentError,
)
from backend.app.database.enums import DocumentStatus
from backend.app.services import DocumentIngestionService


class FakeSession:
    def __init__(self) -> None:
        self.commits = 0
        self.rollbacks = 0

    async def commit(self) -> None:
        self.commits += 1

    async def rollback(self) -> None:
        self.rollbacks += 1


class FakeRepository:
    def __init__(self) -> None:
        self.documents: dict[str, SimpleNamespace] = {}
        self.chunk_references = []

    async def get_by_hash(self, **kwargs: object):
        return next(
            (
                document
                for document in self.documents.values()
                if document.file_hash == kwargs["file_hash"]
            ),
            None,
        )

    async def create_document(self, **kwargs: object) -> SimpleNamespace:
        record = SimpleNamespace(
            id="document-1",
            status=DocumentStatus.PENDING.value,
            chunk_count=0,
            embedding_dimension=None,
            **kwargs,
        )
        self.documents[record.id] = record
        return record

    async def update_status(self, *, document_id: str, status, **kwargs: object):
        record = self.documents[document_id]
        record.status = status.value if isinstance(status, DocumentStatus) else status
        for key, value in kwargs.items():
            setattr(record, key, value)
        if record.status == DocumentStatus.COMPLETED.value:
            record.chunk_count = len(self.chunk_references)
        return record

    async def add_chunk_references(self, **kwargs: object) -> list[object]:
        self.chunk_references = list(kwargs["chunk_references"])
        return self.chunk_references

    async def get_by_id(self, *, document_id: str, **kwargs: object):
        return self.documents.get(document_id)


class FakeLoader:
    def load(self, path: Path) -> list[Document]:
        return [
            Document(
                page_content="A deterministic source page.",
                metadata={"source": str(path), "page_number": 1},
            )
        ]


class FakeParser:
    def parse(self, documents: Sequence[Document]) -> list[Document]:
        return list(documents)


class FakeCleaner:
    def clean(self, documents: Sequence[Document]) -> list[Document]:
        return list(documents)


class FakeChunker:
    def split(self, documents: Sequence[Document]) -> list[Document]:
        return [
            Document(
                page_content=f"Chunk {index}.",
                metadata={
                    "chunk_id": f"chunk-{index}",
                    "chunk_index": index,
                    "page_number": 1,
                },
            )
            for index in (1, 2)
        ]


class EmptyChunker:
    def split(self, documents: Sequence[Document]) -> list[Document]:
        return []


def _service(
    repository: FakeRepository,
    session: FakeSession,
    vector_store,
    *,
    chunker: FakeChunker | EmptyChunker | None = None,
) -> DocumentIngestionService:
    return DocumentIngestionService(
        session=session,
        repository=repository,
        loader=FakeLoader(),
        parser=FakeParser(),
        cleaner=FakeCleaner(),
        chunker=chunker or FakeChunker(),
        vector_store=vector_store,
        embedding_provider_name="fake",
        embedding_model_name="fake-model",
        vector_store_provider_name="memory",
    )


@pytest.mark.asyncio
async def test_ingestion_stores_chunks_and_ownership_metadata(
    sample_pdf,
    in_memory_vector_store,
) -> None:
    repository = FakeRepository()
    session = FakeSession()
    service = _service(repository, session, in_memory_vector_store)

    result = await service.ingest_pdf(
        file_path=sample_pdf,
        organization_id="org-1",
        user_id="user-1",
        knowledge_base_id="kb-1",
    )

    assert result.status == DocumentStatus.COMPLETED.value
    assert result.total_pages == 1
    assert result.chunk_count == 2
    assert len(result.vector_ids) == 2
    assert session.commits == 3
    assert session.rollbacks == 0
    assert all(
        document.metadata["organization_id"] == "org-1"
        and document.metadata["user_id"] == "user-1"
        and document.metadata["knowledge_base_id"] == "kb-1"
        for document in in_memory_vector_store.documents
    )


@pytest.mark.asyncio
async def test_ingestion_rejects_duplicate_file_hash(
    sample_pdf,
    in_memory_vector_store,
) -> None:
    repository = FakeRepository()
    session = FakeSession()
    service = _service(repository, session, in_memory_vector_store)
    options = {
        "file_path": sample_pdf,
        "organization_id": "org-1",
        "user_id": "user-1",
        "knowledge_base_id": "kb-1",
    }

    await service.ingest_pdf(**options)

    with pytest.raises(DuplicateDocumentError):
        await service.ingest_pdf(**options)


@pytest.mark.asyncio
async def test_ingestion_marks_document_failed_when_no_chunks_are_created(
    sample_pdf,
    in_memory_vector_store,
) -> None:
    repository = FakeRepository()
    session = FakeSession()
    service = _service(
        repository,
        session,
        in_memory_vector_store,
        chunker=EmptyChunker(),
    )

    with pytest.raises(DocumentIngestionError):
        await service.ingest_pdf(
            file_path=sample_pdf,
            organization_id="org-1",
            user_id="user-1",
            knowledge_base_id="kb-1",
        )

    assert repository.documents["document-1"].status == DocumentStatus.FAILED.value
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_ingestion_rejects_non_pdf_paths(
    tmp_path,
    in_memory_vector_store,
) -> None:
    unsupported_file = tmp_path / "notes.txt"
    unsupported_file.write_text("not a PDF", encoding="utf-8")
    service = _service(FakeRepository(), FakeSession(), in_memory_vector_store)

    with pytest.raises(DocumentIngestionError):
        await service.ingest_pdf(
            file_path=unsupported_file,
            organization_id="org-1",
            user_id="user-1",
            knowledge_base_id="kb-1",
        )
