from types import SimpleNamespace

from backend.app.core.config import settings
from backend.app.vectorstores import qdrant_store
from backend.app.vectorstores.qdrant_store import QdrantVectorStore


def test_qdrant_client_is_shared_for_local_storage(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(qdrant_store, "_shared_client", None)
    monkeypatch.setattr(settings, "qdrant_url", None)
    monkeypatch.setattr(settings, "qdrant_path", str(tmp_path))
    embedding_provider = SimpleNamespace(
        provider_name="test",
        model_name="test-model",
    )

    first_store = QdrantVectorStore(
        embedding_provider=embedding_provider,
        organization_id="org-test",
        user_id="user-test",
        knowledge_base_id="kb-test",
    )
    second_store = QdrantVectorStore(
        embedding_provider=embedding_provider,
        organization_id="org-test",
        user_id="user-test",
        knowledge_base_id="kb-test",
    )

    assert first_store._client is second_store._client

    qdrant_store.close_shared_qdrant_client()
