from types import SimpleNamespace

from langchain_core.documents import Document

import backend.app.api.routes as routes_module
from backend.app.auth import create_access_token


def _auth_headers() -> dict[str, str]:
    token = create_access_token(
        user_id="test-user",
        organization_id="test-org",
        expires_minutes=60,
    )
    return {"Authorization": f"Bearer {token}"}


class FakeRepository:
    def __init__(self, session: object) -> None:
        self.session = session


class FakeDocumentIngestionService:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    async def ingest_pdf(self, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            document_id="document-123",
            status="completed",
            total_pages=2,
            chunk_count=3,
            vector_ids=("vector-1", "vector-2", "vector-3"),
        )


def test_health_endpoint_returns_healthy(client) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_rag_query_requires_a_bearer_token(client) -> None:
    response = client.post(
        "/api/v1/rag/query",
        json={
            "knowledge_base_id": "test-kb",
            "query": "What is recommended?",
            "k": 5,
        },
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_rag_query_rejects_an_invalid_token(client) -> None:
    response = client.post(
        "/api/v1/rag/query",
        headers={"Authorization": "Bearer invalid-token"},
        json={
            "knowledge_base_id": "test-kb",
            "query": "What is recommended?",
            "k": 5,
        },
    )

    assert response.status_code == 401


def test_owner_can_upload_a_pdf(
    client,
    in_memory_vector_store,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        routes_module,
        "DocumentRepository",
        FakeRepository,
    )
    monkeypatch.setattr(
        routes_module,
        "DocumentIngestionService",
        FakeDocumentIngestionService,
    )
    monkeypatch.setattr(
        routes_module,
        "get_vector_store",
        lambda **kwargs: in_memory_vector_store,
    )

    response = client.post(
        "/api/v1/documents",
        headers=_auth_headers(),
        data={"knowledge_base_id": "test-kb"},
        files={
            "file": (
                "guidelines.pdf",
                b"%PDF-1.4 deterministic test content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201
    assert response.json() == {
        "document_id": "document-123",
        "status": "completed",
        "filename": "guidelines.pdf",
        "total_pages": 2,
        "chunk_count": 3,
        "vector_count": 3,
    }


def test_rag_query_returns_grounded_citations(
    client,
    fake_llm_provider,
    in_memory_vector_store,
    monkeypatch,
) -> None:
    in_memory_vector_store.add_documents(
        [
            Document(
                page_content="A healthy diet is recommended.",
                metadata={
                    "organization_id": "test-org",
                    "user_id": "test-user",
                    "knowledge_base_id": "test-kb",
                    "document_id": "document-123",
                    "chunk_id": "chunk-1",
                    "filename": "guidelines.pdf",
                    "page_number": 10,
                },
            )
        ]
    )
    monkeypatch.setattr(
        routes_module,
        "get_vector_store",
        lambda **kwargs: in_memory_vector_store,
    )

    response = client.post(
        "/api/v1/rag/query",
        headers=_auth_headers(),
        json={
            "knowledge_base_id": "test-kb",
            "query": "What diet is recommended?",
            "k": 5,
            "document_id": "document-123",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert body["citations"] == ["S1"]
    assert body["sources"][0]["citation_id"] == "S1"
    assert body["retrieved_chunk_count"] == 1
    assert fake_llm_provider.calls


def test_upload_rejects_non_pdf_files(client) -> None:
    response = client.post(
        "/api/v1/documents",
        headers=_auth_headers(),
        data={"knowledge_base_id": "test-kb"},
        files={
            "file": (
                "notes.txt",
                b"not a PDF",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_UPLOAD"
