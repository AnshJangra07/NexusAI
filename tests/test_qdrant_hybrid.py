"""Hybrid Qdrant tests use real in-memory Qdrant and deterministic fake embeddings."""
import pytest
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from backend.app.core.config import settings
from backend.app.core.exceptions import VectorStoreError
from backend.app.vectorstores import qdrant_store
from backend.app.vectorstores.hybrid_schema import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    hybrid_collection_name,
    hybrid_data_name,
)
from backend.app.vectorstores.migrate_hybrid import migrate_collection


class DenseProvider:
    provider_name = "test"
    model_name = "test-dense"

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [
            [0.0, 1.0, 0.0] if "rare" in text else [1.0, 0.0, 0.0]
            for text in texts
        ]


class SparseProvider:
    def embed_query(self, text):
        indices = sorted({ord(word[0]) for word in text.split() if word != "empty"})
        return models.SparseVector(indices=indices, values=[1.0] * len(indices))

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def hybrid_client(monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(qdrant_store, "get_shared_qdrant_client", lambda: client)
    monkeypatch.setattr(qdrant_store, "get_sparse_embedding_provider", SparseProvider)
    monkeypatch.setattr(settings, "qdrant_retrieval_mode", "legacy_dense")
    monkeypatch.setattr(settings, "qdrant_hybrid_prefetch_k", 50)
    yield client
    client.close()


def make_store(user_id="u"):
    return qdrant_store.QdrantVectorStore(
        DenseProvider(),
        organization_id="org",
        user_id=user_id,
        knowledge_base_id="kb",
    )


def doc(text, chunk_id, document_id="doc"):
    return Document(
        page_content=text,
        metadata={"chunk_id": chunk_id, "document_id": document_id},
    )


def test_migrate_dense_then_hybrid_search_and_delete(hybrid_client, monkeypatch):
    legacy = make_store()
    ids = legacy.add_documents(
        [doc("common", "a"), doc("rare", "b"), doc("rare", "c", "other-doc")]
    )
    outsider = make_store("other-user")
    outsider.add_documents([doc("rare", "outside")])

    source = legacy.collection_name
    assert hybrid_client.count(source, exact=True).count == 4

    # Switching before migration must never silently create an empty collection.
    monkeypatch.setattr(settings, "qdrant_retrieval_mode", "hybrid")
    with pytest.raises(VectorStoreError):
        make_store().similarity_search("rare", k=2)
    assert not hybrid_client.collection_exists(hybrid_collection_name(source))

    assert migrate_collection(
        hybrid_client, source, sparse_provider=SparseProvider(), expected_count=4, batch_size=2
    ) == 4
    assert hybrid_client.count(source, exact=True).count == 4
    assert hybrid_client.count(hybrid_collection_name(source), exact=True).count == 4
    copied = hybrid_client.retrieve(
        hybrid_collection_name(source), ids=ids, with_vectors=True, with_payload=True
    )
    assert {str(point.id) for point in copied} == set(ids)
    assert all(DENSE_VECTOR in point.vector and SPARSE_VECTOR in point.vector for point in copied)

    with pytest.raises(VectorStoreError):
        legacy.similarity_search("rare", k=2)

    hybrid = make_store()
    matches = hybrid.similarity_search("rare", k=3, document_id="doc")
    assert {doc.metadata["chunk_id"] for doc in matches} == {"a", "b"}
    assert all(doc.metadata["user_id"] == "u" for doc in matches)

    new_ids = hybrid.add_documents([doc("rare", "new")])
    assert len(new_ids) == 1
    assert hybrid_client.count(hybrid.collection_name, exact=True).count == 5
    hybrid.delete_chunks(["b"])
    assert hybrid_client.count(hybrid.collection_name, exact=True).count == 4
    assert hybrid_client.count(source, exact=True).count == 4

    # Dense-only fallback uses the same current data, not the old snapshot.
    monkeypatch.setattr(settings, "qdrant_retrieval_mode", "hybrid_dense")
    fallback = make_store()
    matches = fallback.similarity_search("rare", k=3, document_id="doc")
    assert {doc.metadata["chunk_id"] for doc in matches} == {"a", "new"}
    assert fallback.collection_name == hybrid.collection_name


def test_hybrid_new_knowledge_base_and_empty_sparse_query(hybrid_client, monkeypatch):
    monkeypatch.setattr(settings, "qdrant_retrieval_mode", "hybrid")
    store = make_store()
    store.add_documents([doc("common", "a"), doc("empty", "b")])
    assert hybrid_client.collection_exists(store.collection_name)
    assert len(store.similarity_search("empty", k=2)) == 2


def test_failed_migration_is_unpublished_and_resumable(hybrid_client, monkeypatch):
    class BrokenSparse(SparseProvider):
        def embed_documents(self, texts):
            raise RuntimeError("Simulated sparse model exception")

    legacy = make_store()
    legacy.add_documents([doc("rare", "a")])
    source = legacy.collection_name
    with pytest.raises(RuntimeError, match="Simulated"):
        migrate_collection(hybrid_client, source, sparse_provider=BrokenSparse())
    assert hybrid_client.collection_exists(hybrid_data_name(source))
    assert not hybrid_client.collection_exists(hybrid_collection_name(source))
    assert hybrid_client.count(source, exact=True).count == 1

    with pytest.raises(RuntimeError, match="--resume"):
        migrate_collection(hybrid_client, source, sparse_provider=SparseProvider())

    assert migrate_collection(
        hybrid_client, source, sparse_provider=SparseProvider(), resume=True
    ) == 1
    assert hybrid_client.collection_exists(hybrid_collection_name(source))


def test_hybrid_alias_survives_local_client_restart(tmp_path, monkeypatch):
    path = str(tmp_path / "qdrant")
    client = QdrantClient(path=path)
    monkeypatch.setattr(qdrant_store, "get_shared_qdrant_client", lambda: client)
    monkeypatch.setattr(settings, "qdrant_retrieval_mode", "legacy_dense")
    try:
        legacy = make_store()
        legacy.add_documents([doc("rare", "a")])
        source = legacy.collection_name
        migrate_collection(client, source, sparse_provider=SparseProvider())
    finally:
        client.close()

    reopened = QdrantClient(path=path)
    try:
        assert reopened.collection_exists(hybrid_collection_name(source))
        assert reopened.count(hybrid_collection_name(source), exact=True).count == 1
        assert reopened.count(source, exact=True).count == 1
    finally:
        reopened.close()
