import json
import os
import re
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from redis.exceptions import RedisError

os.environ["AUTH_JWT_SECRET_KEY"] = "pytest-only-auth-secret-that-is-long-enough"


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self._embedding_dimension: int | None = None

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return "fake-embedding-model"

    @property
    def embedding_dimension(self) -> int | None:
        return self._embedding_dimension

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        vectors = [
            [
                float(len(text)),
                float(sum(map(ord, text)) % 997),
                1.0,
            ]
            for text in texts
        ]
        self._record_embedding_dimension(vectors)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vector = [
            float(len(text)),
            float(sum(map(ord, text)) % 997),
            1.0,
        ]
        self._record_embedding_dimension([vector])
        return vector

    def _record_embedding_dimension(
        self,
        vectors: Sequence[Sequence[float]],
    ) -> None:
        if vectors:
            self._embedding_dimension = len(vectors[0])


class FakeLLMProvider:
    def __init__(
        self,
        answer: str = "A grounded answer [S1].",
    ) -> None:
        self.answer = answer
        self.calls: list[tuple[str, str]] = []

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.answer

    def generate_structured(self, *, system_prompt, user_prompt, schema_name, schema):
        answer = self.generate(system_prompt=system_prompt, user_prompt=user_prompt)
        if schema_name != "grounded_answer":
            return answer
        # Existing endpoint fixtures keep specifying plain cited answer text.
        citations = list(dict.fromkeys(re.findall(r"S\d+", answer)))
        text = re.sub(r"\s*\[\s*(?:S\d+\s*,\s*)*S\d+\s*\]", "", answer)
        return json.dumps({"status": "answered", "blocks": [
            {"text": text, "citations": citations}
        ]})


class InMemoryVectorStore:
    def __init__(self) -> None:
        self.documents: list[Document] = []
        self.embedding_provider = FakeEmbeddingProvider()
        self._next_id = 1
        self.last_query: str | None = None
        self.last_k: int | None = None
        self.last_document_id: str | None = None

    def add_documents(
        self,
        documents: Sequence[Document],
    ) -> list[str]:
        vector_ids: list[str] = []
        for document in documents:
            vector_id = f"fake-vector-{self._next_id}"
            self._next_id += 1
            metadata = dict(document.metadata)
            metadata["vector_id"] = vector_id
            self.documents.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )
            vector_ids.append(vector_id)
        if documents:
            self.embedding_provider.embed_documents(
                [document.page_content for document in documents]
            )
        return vector_ids

    def similarity_search(
        self,
        query: str,
        *,
        k: int | None = None,
        document_id: str | None = None,
    ) -> list[Document]:
        self.last_query = query
        self.last_k = k
        self.last_document_id = document_id
        query_terms = set(query.lower().split())
        candidates = [
            document
            for document in self.documents
            if document_id is None or document.metadata.get("document_id") == document_id
        ]
        ranked = sorted(
            candidates,
            key=lambda document: sum(term in document.page_content.lower() for term in query_terms),
            reverse=True,
        )
        return ranked[:k] if k is not None else ranked

    def delete_chunks(self, vector_ids: Sequence[str]) -> None:
        ids_to_delete = set(vector_ids)
        self.documents = [
            document
            for document in self.documents
            if document.metadata.get("vector_id") not in ids_to_delete
        ]


class FakeDatabaseResult:
    def scalar_one_or_none(self) -> SimpleNamespace:
        return SimpleNamespace(
            id="membership-123",
            organization_id="test-org",
            user_id="test-user",
            role="owner",
            is_active=True,
        )

    def scalar_one(self) -> int:
        return 1


class FakeDatabaseSession:
    async def execute(self, *args: object, **kwargs: object) -> FakeDatabaseResult:
        return FakeDatabaseResult()

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None


class FakeRedisClient:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.counters: dict[str, int] = {}

    async def ping(self) -> bool:
        if not self.available:
            raise ConnectionError("Fake Redis unavailable.")
        return True

    async def eval(
        self,
        script: str,
        number_of_keys: int,
        key: str,
        expiry: int,
    ) -> list[int]:
        if not self.available:
            raise RedisError("Fake Redis unavailable.")
        count = self.counters.get(key, 0) + 1
        self.counters[key] = count
        return [count, expiry]

    async def delete(self, key: str) -> int:
        return int(self.counters.pop(key, None) is not None)


class AllowAllRateLimiter:
    async def check(
        self,
        *,
        scope: str,
        identifier: str,
        limit: int,
        window_seconds: int,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            allowed=True,
            limit=limit,
            remaining=limit - 1,
            retry_after=0,
            reset_after=window_seconds,
            current=1,
        )


@pytest.fixture
def fake_embedding_provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def fake_llm_provider() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def in_memory_vector_store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
def fake_database_session() -> FakeDatabaseSession:
    return FakeDatabaseSession()


@pytest.fixture
def fake_redis_client() -> FakeRedisClient:
    return FakeRedisClient()


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    pdf.new_page().insert_text(
        (72, 72),
        "A deterministic sample document for tests.",
    )
    pdf.new_page().insert_text(
        (72, 72),
        "Second page with additional sample text.",
    )
    pdf.save(path)
    pdf.close()
    return path


@pytest.fixture
def app(
    monkeypatch: pytest.MonkeyPatch,
    fake_embedding_provider: FakeEmbeddingProvider,
    fake_llm_provider: FakeLLMProvider,
    fake_database_session: FakeDatabaseSession,
    fake_redis_client: FakeRedisClient,
) -> FastAPI:
    import backend.app.api.app as app_module
    import backend.app.api.rate_limit_middleware as middleware_module
    import backend.app.rate_limiting.dependencies as rate_dependencies
    from backend.app.api.app import create_app
    from backend.app.api.dependencies import (
        get_database_session_dependency,
        get_embedding_provider_dependency,
        get_llm_provider_dependency,
    )
    from backend.app.rate_limiting.service import get_redis_client

    async def database_override() -> AsyncIterator[FakeDatabaseSession]:
        yield fake_database_session

    app_instance = create_app()
    app_instance.dependency_overrides.update(
        {
            get_database_session_dependency: database_override,
            get_embedding_provider_dependency: lambda: fake_embedding_provider,
            get_llm_provider_dependency: lambda: fake_llm_provider,
            get_redis_client: lambda: fake_redis_client,
        }
    )

    rate_limiter = AllowAllRateLimiter()
    monkeypatch.setattr(
        middleware_module,
        "get_rate_limiter",
        lambda: rate_limiter,
    )
    monkeypatch.setattr(
        rate_dependencies,
        "get_rate_limiter",
        lambda: rate_limiter,
    )

    async def noop() -> None:
        return None

    monkeypatch.setattr(app_module, "close_shared_resources", noop)
    monkeypatch.setattr(app_module, "close_rate_limiter", noop)
    monkeypatch.setattr(app_module, "close_database_connection", noop)
    return app_instance


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def database_integration() -> None:
    if os.getenv("RUN_DATABASE_INTEGRATION_TESTS") != "1":
        pytest.skip("Set RUN_DATABASE_INTEGRATION_TESTS=1 to run MySQL integration tests.")


@pytest.fixture
def ml_integration() -> None:
    if os.getenv("RUN_ML_INTEGRATION_TESTS") != "1":
        pytest.skip("Set RUN_ML_INTEGRATION_TESTS=1 to run live model integration tests.")
