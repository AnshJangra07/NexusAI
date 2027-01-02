"""Offline migration contracts using the real Qdrant local client and server-call mocks."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient, models

from backend.app.core.config import settings
from backend.app.vectorstores import qdrant_store
from backend.app.vectorstores.hybrid_schema import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    create_hybrid_collection,
)
from evals.retrieval.benchmark_ann import query_dense
from evals.runners.migrate_qdrant_server import copy_points

CORPUS = {"point_count": 3, "dimension": 3, "knowledge_base_id": "kb"}


def point(i, *, user="eval-user", vector=None):
    return models.PointStruct(
        id=i,
        vector=vector or {
            DENSE_VECTOR: [1.0, float(i), 0.0],
            SPARSE_VECTOR: models.SparseVector(indices=[i, 42], values=[1.0, 0.5]),
        },
        payload={
            "page_content": f"Test document {i}",
            "metadata": {
                "organization_id": "eval-org", "user_id": user, "knowledge_base_id": "kb",
                "document_id": f"doc-{i}", "chunk_id": f"chunk-{i}",
            },
        },
    )


@pytest.fixture
def stores():
    source = QdrantClient(":memory:")
    target = QdrantClient(":memory:")
    create_hybrid_collection(source, "source", 3)
    create_hybrid_collection(target, "target", 3)
    source.upsert("source", [point(i) for i in range(1, 4)], wait=True)
    yield source, target
    source.close()
    target.close()


def copy(stores, *, published=False):
    return copy_points(*stores, "source", "target", CORPUS,
                       batch_size=2, published=published)


def test_copy_verifies_all_points_and_resumes_without_writes(stores, monkeypatch):
    source, target = stores
    target.upsert("target", [point(1)], wait=True)
    assert copy(stores) == 3
    assert source.count("source", exact=True).count == 3
    assert target.count("target", exact=True).count == 3
    monkeypatch.setattr(target, "upsert", Mock(side_effect=AssertionError("Unexpected write")))
    assert copy(stores, published=True) == 3
    target.upsert.assert_not_called()


def test_resume_refuses_conflicting_point(stores):
    _, target = stores
    target.upsert("target", [point(1, user="different-user")], wait=True)
    with pytest.raises(RuntimeError, match="payload mismatch"):
        copy(stores)
    assert target.count("target", exact=True).count == 1


def test_resume_refuses_vector_mismatch(stores):
    _, target = stores
    conflicting = point(1)
    conflicting.vector[DENSE_VECTOR] = [0.0, 0.0, 1.0]
    target.upsert("target", [conflicting], wait=True)
    with pytest.raises(RuntimeError, match="Dense vector mismatch"):
        copy(stores)


def test_published_target_is_never_repaired(stores):
    _, target = stores
    with pytest.raises(RuntimeError, match="Published target"):
        copy(stores, published=True)
    assert target.count("target", exact=True).count == 0


def test_source_namespace_rejected(stores):
    source, target = stores
    source.upsert("source", [point(1, user="different-user")], wait=True)
    with pytest.raises(RuntimeError, match="Invalid evaluation point"):
        copy(stores)
    assert target.count("target", exact=True).count == 0


def make_store(monkeypatch, *, remote):
    client = Mock()
    monkeypatch.setattr(qdrant_store, "get_shared_qdrant_client", lambda: client)
    monkeypatch.setattr(settings, "qdrant_url", "http://127.0.0.1:6333" if remote else None)
    monkeypatch.setattr(settings, "qdrant_retrieval_mode", "hybrid")
    monkeypatch.setattr(settings, "qdrant_hnsw_ef", 128)
    monkeypatch.setattr(settings, "qdrant_exact_search", True)
    monkeypatch.setattr(qdrant_store, "get_sparse_embedding_provider", lambda: SimpleNamespace(
        embed_query=lambda _: models.SparseVector(indices=[1], values=[1.0])
    ))
    store = qdrant_store.QdrantVectorStore(
        SimpleNamespace(provider_name="test", model_name="test"),
        organization_id="eval-org", user_id="eval-user", knowledge_base_id="kb",
    )
    return store, client


@pytest.mark.parametrize("remote", [False, True])
def test_dense_prefetch_only_receives_server_search_parameters(monkeypatch, remote):
    store, client = make_store(monkeypatch, remote=remote)
    scope = store._build_search_filter("doc-1")
    store._search(query="test", query_vector=[1, 0, 0], search_filter=scope, result_limit=10)
    kwargs = client.query_points.call_args.kwargs
    dense, sparse = kwargs["prefetch"]
    assert dense.filter == sparse.filter == kwargs["query_filter"] == scope
    assert len(scope.must) == 4
    assert sparse.params is None
    if remote:
        assert dense.params.hnsw_ef == 128
        assert dense.params.exact is True
    else:
        assert dense.params is None


def test_dense_fallback_honors_parameters(monkeypatch):
    store, client = make_store(monkeypatch, remote=True)
    store.retrieval_mode = "hybrid_dense"
    store._search(query="test", query_vector=[1, 0, 0],
                  search_filter=store._build_search_filter(), result_limit=10)
    kwargs = client.query_points.call_args.kwargs
    assert kwargs["using"] == DENSE_VECTOR
    assert kwargs["search_params"].exact is True
    assert kwargs["search_params"].hnsw_ef == 128


def test_ann_probe_uses_same_scope_and_vector(monkeypatch):
    store, client = make_store(monkeypatch, remote=True)
    client.query_points.return_value = SimpleNamespace(
        points=[SimpleNamespace(id=i) for i in [1, 2]],
    )
    vector = [0.0, 1.0, 0.0]
    exact, _ = query_dense(store, vector, k=2, ef=2, exact=True)
    ann, _ = query_dense(store, vector, k=2, ef=64, exact=False)
    a, b = [call.kwargs for call in client.query_points.call_args_list]
    assert a["query"] == b["query"] == vector
    assert a["query_filter"] == b["query_filter"] == store._build_search_filter()
    assert a["search_params"].exact and not b["search_params"].exact
    assert exact == ann == {"1", "2"}
    assert not a["with_payload"] and not b["with_vectors"]


def test_publish_only_after_index_and_full_copy(stores, monkeypatch):
    from backend.app.vectorstores.hybrid_schema import (
        INDEXING_THRESHOLD_KB,
        PAYLOAD_INDEX_FIELDS,
        hybrid_collection_name,
        hybrid_data_name,
    )
    from evals.runners import migrate_qdrant_server as migration

    source, target = stores
    corpus = {**CORPUS, "collection": "nexus_test", "dataset_sha256": "hash"}
    alias, physical = hybrid_collection_name("nexus_test"), hybrid_data_name("nexus_test")
    # Reuse the real local client under a fake server metadata facade; no live HNSW test.
    create_hybrid_collection(source, physical, 3)
    source.upsert(physical, [point(i) for i in range(1, 4)], wait=True)
    source.update_collection_aliases([
        models.CreateAliasOperation(create_alias=models.CreateAlias(
            collection_name=physical, alias_name=alias,
        )),
    ])
    # Local mode ignores actual HNSW/index operations, so emulate the metadata only.
    real_get = target.get_collection

    def info(name):
        result = real_get(name)
        result.config.hnsw_config = models.HnswConfig(
            m=16, ef_construct=128, full_scan_threshold=INDEXING_THRESHOLD_KB,
            max_indexing_threads=0, on_disk=False,
        )
        result.config.optimizer_config.indexing_threshold = INDEXING_THRESHOLD_KB
        result.payload_schema = {
            field: models.PayloadIndexInfo(data_type=models.PayloadSchemaType.KEYWORD, points=3)
            for field in PAYLOAD_INDEX_FIELDS
        }
        return result

    monkeypatch.setattr(target, "get_collection", info)
    monkeypatch.setattr(target, "update_collection", Mock(return_value=True))

    def check_index(client, name, timeout):
        assert not client.collection_exists(alias)
        assert client.count(name, exact=True).count == 3
        result = info(name)
        result.indexed_vectors_count = 3
        return result

    monkeypatch.setattr(migration, "wait_for_index", check_index)
    report = migration.migrate(source, target, corpus)
    assert report["point_count"] == 3
    assert target.collection_exists(alias)
    assert target.count(alias, exact=True).count == source.count(alias, exact=True).count == 3
    with pytest.raises(RuntimeError, match="Target exists"):
        migration.migrate(source, target, corpus)
