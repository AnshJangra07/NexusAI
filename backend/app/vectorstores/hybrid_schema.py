"""Versioned Qdrant hybrid schema and publication helpers."""

from qdrant_client import QdrantClient, models

from backend.app.core.exceptions import VectorStoreError

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
HYBRID_SUFFIX = "_hybrid_bm25_v1"
PAYLOAD_INDEX_FIELDS = (
    "metadata.organization_id",
    "metadata.user_id",
    "metadata.knowledge_base_id",
    "metadata.document_id",
)
INDEXING_THRESHOLD_KB = 1000  # Lower than the default for this small benchmark.


def ensure_payload_indexes(client: QdrantClient, name: str) -> None:
    schema = client.get_collection(name).payload_schema
    for field in PAYLOAD_INDEX_FIELDS:
        if field not in schema:
            client.create_payload_index(
                collection_name=name, field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
            )
        elif schema[field].data_type != models.PayloadSchemaType.KEYWORD:
            raise VectorStoreError(message=f"Unexpected payload index type: {field}")


def hybrid_collection_name(legacy_name: str) -> str:
    """Stable alias, published only after the hybrid collection is ready."""
    return legacy_name + HYBRID_SUFFIX


def hybrid_data_name(legacy_name: str) -> str:
    return hybrid_collection_name(legacy_name) + "_data"


def create_hybrid_collection(
    client: QdrantClient, name: str, dimension: int, *,
    server: bool = False, bulk: bool = False, m: int = 16, ef_construct: int = 128,
) -> None:
    options = {}
    if server and bulk:
        options = {
            "hnsw_config": models.HnswConfigDiff(
                m=m, ef_construct=ef_construct, full_scan_threshold=INDEXING_THRESHOLD_KB,
            ),
            "optimizers_config": models.OptimizersConfigDiff(
                indexing_threshold=0,
            ),
        }
    if not client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE_VECTOR: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
        **options,
    ):
        raise VectorStoreError(message="Hybrid collection could not be created.")
    if server:
        ensure_payload_indexes(client, name)


def collection_dimension(client: QdrantClient, name: str, *, hybrid: bool) -> int:
    params = client.get_collection(name).config.params
    vectors = params.vectors
    if hybrid:
        sparse = params.sparse_vectors or {}
        if not isinstance(vectors, dict) or DENSE_VECTOR not in vectors:
            raise VectorStoreError(message="Hybrid dense vector configuration is missing.")
        if SPARSE_VECTOR not in sparse or sparse[SPARSE_VECTOR].modifier != models.Modifier.IDF:
            raise VectorStoreError(message="Hybrid BM25 IDF configuration is missing.")
        dense = vectors[DENSE_VECTOR]
    else:
        if not isinstance(vectors, models.VectorParams):
            raise VectorStoreError(message="Expected a legacy unnamed dense vector.")
        dense = vectors
    if dense.distance != models.Distance.COSINE or dense.size < 1:
        raise VectorStoreError(message="Unexpected dense vector configuration.")
    return dense.size


def publish_hybrid_collection(client: QdrantClient, legacy_name: str) -> None:
    alias = hybrid_collection_name(legacy_name)
    if client.collection_exists(alias):
        raise VectorStoreError(message="Hybrid alias already exists; refusing to replace it.")
    if not client.update_collection_aliases(
        change_aliases_operations=[
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=hybrid_data_name(legacy_name),
                    alias_name=alias,
                )
            )
        ]
    ):
        raise VectorStoreError(message="Hybrid collection alias could not be published.")
