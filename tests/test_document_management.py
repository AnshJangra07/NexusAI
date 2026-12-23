from datetime import datetime
from types import SimpleNamespace

import pytest

from backend.app.core.exceptions import (
    DocumentDeletionError,
    DocumentNotFoundError,
)
from backend.app.database.enums import DocumentStatus
from backend.app.services.document_management import (
    DocumentManagementService,
)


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
        now = datetime(2026, 1, 1)
        self.document = SimpleNamespace(
            id="document-1",
            organization_id="org-1",
            user_id="user-1",
            knowledge_base_id="kb-1",
            filename="sample.pdf",
            status=DocumentStatus.COMPLETED.value,
            file_size_bytes=100,
            total_pages=2,
            chunk_count=1,
            embedding_provider="fake",
            embedding_model="fake-model",
            embedding_dimension=3,
            vector_store_provider="memory",
            error_message=None,
            created_at=now,
            updated_at=now,
        )
        self.vector_ids = ["vector-1"]
        self.last_knowledge_base_id = None

    async def list_documents(self, **kwargs: object) -> list[SimpleNamespace]:
        self.last_knowledge_base_id = kwargs["knowledge_base_id"]
        if (
            kwargs["organization_id"] == self.document.organization_id
            and kwargs["user_id"] == self.document.user_id
            and kwargs["knowledge_base_id"] in (None, self.document.knowledge_base_id)
        ):
            return [self.document]
        return []

    async def count_documents(self, **kwargs: object) -> int:
        documents = await self.list_documents(**kwargs)
        return len(documents)

    async def get_by_id(self, **kwargs: object):
        if (
            kwargs["document_id"] == self.document.id
            and kwargs["organization_id"] == self.document.organization_id
            and kwargs["user_id"] == self.document.user_id
        ):
            return self.document
        return None

    async def get_by_id_for_update(self, **kwargs: object):
        return await self.get_by_id(**kwargs)

    async def list_vector_ids(self, **kwargs: object) -> list[str]:
        return list(self.vector_ids)

    async def update_status(self, *, status, **kwargs: object) -> None:
        self.document.status = status.value

    async def delete_document_record(self, **kwargs: object) -> bool:
        self.document = None
        return True


class RecordingVectorStore:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.deleted_ids: list[str] = []
        self.error = error

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if self.error is not None:
            raise self.error
        self.deleted_ids.extend(chunk_ids)


def _service() -> tuple[DocumentManagementService, FakeRepository, FakeSession]:
    session = FakeSession()
    repository = FakeRepository()
    service = DocumentManagementService(
        session=session,
        repository=repository,
    )
    return service, repository, session


@pytest.mark.asyncio
async def test_list_documents_normalizes_knowledge_base_id() -> None:
    service, repository, _ = _service()

    result = await service.list_documents(
        organization_id="org-1",
        user_id="user-1",
        knowledge_base_id=" kb-1 ",
        offset=0,
        limit=10,
    )

    assert result.total == 1
    assert result.documents[0].filename == "sample.pdf"
    assert result.offset == 0
    assert result.limit == 10
    assert repository.last_knowledge_base_id == "kb-1"


@pytest.mark.asyncio
async def test_get_document_enforces_owner_scope() -> None:
    service, _, _ = _service()

    with pytest.raises(DocumentNotFoundError):
        await service.get_document(
            document_id="document-1",
            organization_id="org-1",
            user_id="another-user",
        )


@pytest.mark.asyncio
async def test_delete_document_removes_vectors_and_record() -> None:
    service, repository, session = _service()
    vector_store = RecordingVectorStore()

    await service.delete_document(
        document_id="document-1",
        organization_id="org-1",
        user_id="user-1",
        vector_store=vector_store,
    )

    assert vector_store.deleted_ids == ["vector-1"]
    assert repository.document is None
    assert session.commits == 1


@pytest.mark.asyncio
async def test_delete_document_rolls_back_vector_store_errors() -> None:
    service, repository, session = _service()

    with pytest.raises(DocumentDeletionError):
        await service.delete_document(
            document_id="document-1",
            organization_id="org-1",
            user_id="user-1",
            vector_store=RecordingVectorStore(error=RuntimeError("vector store failed")),
        )

    assert repository.document is not None
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_delete_document_rejects_unknown_document() -> None:
    service, _, _ = _service()

    with pytest.raises(DocumentNotFoundError):
        await service.delete_document(
            document_id="missing",
            organization_id="org-1",
            user_id="user-1",
            vector_store=RecordingVectorStore(),
        )
