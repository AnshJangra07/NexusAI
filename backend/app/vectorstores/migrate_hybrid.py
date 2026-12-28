"""Offline, non-destructive migration from a legacy Qdrant collection to hybrid.

Stop all readers/writers that use the collection before invoking the CLI.
The ready alias is published only after every copied point has been checked.
"""
import argparse
import re
from math import isclose, isfinite

from qdrant_client import QdrantClient, models

from backend.app.embeddings.sparse import (
    BM25EmbeddingProvider,
    get_sparse_embedding_provider,
)
from backend.app.vectorstores.hybrid_schema import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    collection_dimension,
    create_hybrid_collection,
    hybrid_collection_name,
    hybrid_data_name,
    publish_hybrid_collection,
)
from backend.app.vectorstores.qdrant_store import (
    close_shared_qdrant_client,
    get_shared_qdrant_client,
)


def migrate_collection(
    client: QdrantClient,
    source: str,
    *,
    sparse_provider: BM25EmbeddingProvider,
    expected_count: int | None = None,
    batch_size: int = 128,
    resume: bool = False,
) -> int:
    if not re.fullmatch(r"nexus_[0-9a-f]{32}", source):
        raise ValueError("Expected an original NexusAI collection name.")
    if not 1 <= batch_size <= 1000:
        raise ValueError("Batch size must be between 1 and 1000.")
    if not client.collection_exists(source):
        raise RuntimeError(f"Legacy collection not found: {source}")

    target = hybrid_data_name(source)
    alias = hybrid_collection_name(source)
    if client.collection_exists(alias):
        raise RuntimeError("Hybrid index already published. Refusing to overwrite live data.")

    dimension = collection_dimension(client, source, hybrid=False)
    source_count = client.count(collection_name=source, exact=True).count
    if expected_count is not None and source_count != expected_count:
        raise RuntimeError(f"Expected {expected_count} points, found {source_count}.")

    if client.collection_exists(target):
        if not resume:
            raise RuntimeError("Unpublished staging index exists. Use --resume to verify/re-copy.")
        if collection_dimension(client, target, hybrid=True) != dimension:
            raise RuntimeError("Staging index dimension mismatch.")
    else:
        create_hybrid_collection(client, target, dimension)

    processed = 0
    empty_sparse = 0
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=source,
            limit=batch_size,
            offset=offset,
            with_vectors=True,
            with_payload=True,
        )

        if points:
            texts = []
            for point in points:
                payload = point.payload or {}
                text = payload.get("page_content")
                metadata = payload.get("metadata")
                if (
                    not isinstance(text, str)
                    or not text.strip()
                    or not isinstance(metadata, dict)
                    or not all(
                        isinstance(metadata.get(key), str) and metadata[key].strip()
                        for key in ("organization_id", "user_id", "knowledge_base_id", "chunk_id")
                    )
                    or not isinstance(point.vector, list)
                    or len(point.vector) != dimension
                    or not all(isinstance(v, (float, int)) and isfinite(v) for v in point.vector)
                ):
                    raise RuntimeError(f"Invalid source point: {point.id}")
                texts.append(text)

            sparse_vectors = sparse_provider.embed_documents(texts)
            batch = []
            for point, sparse in zip(points, sparse_vectors, strict=True):
                vectors = {DENSE_VECTOR: point.vector}
                if sparse.indices:
                    vectors[SPARSE_VECTOR] = sparse
                else:
                    empty_sparse += 1
                batch.append(models.PointStruct(id=point.id, vector=vectors, payload=point.payload))

            client.upsert(collection_name=target, points=batch, wait=True)

            # Confirm IDs, payloads and required vectors exist before publication.
            copied = {
                str(point.id): point
                for point in client.retrieve(
                    collection_name=target,
                    ids=[point.id for point in batch],
                    with_vectors=True,
                    with_payload=True,
                )
            }
            for original in batch:
                saved = copied.get(str(original.id))
                if (
                    saved is None
                    or saved.payload != original.payload
                    or not isinstance(saved.vector, dict)
                    or not isinstance(original.vector, dict)
                ):
                    raise RuntimeError(f"Staging verification failed for point {original.id}")

                expected_dense = original.vector[DENSE_VECTOR]
                actual_dense = saved.vector.get(DENSE_VECTOR)
                if (
                    not isinstance(expected_dense, list)
                    or not isinstance(actual_dense, list)
                    or len(actual_dense) != dimension
                    or not all(
                        isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
                        for a, b in zip(expected_dense, actual_dense, strict=True)
                    )
                ):
                    raise RuntimeError(f"Dense vector verification failed for point {original.id}")

                expected_sparse = original.vector.get(SPARSE_VECTOR)
                actual_sparse = saved.vector.get(SPARSE_VECTOR)
                if isinstance(expected_sparse, models.SparseVector):
                    if (
                        not isinstance(actual_sparse, models.SparseVector)
                        or set(expected_sparse.indices) != set(actual_sparse.indices)
                    ):
                        raise RuntimeError(
                            f"Sparse index verification failed for point {original.id}"
                        )
                    actual_values = dict(
                        zip(actual_sparse.indices, actual_sparse.values, strict=True)
                    )
                    if not all(
                        isclose(value, actual_values[index], rel_tol=1e-5, abs_tol=1e-6)
                        for index, value in zip(
                            expected_sparse.indices, expected_sparse.values, strict=True
                        )
                    ):
                        raise RuntimeError(
                            f"Sparse value verification failed for point {original.id}"
                        )
                elif actual_sparse is not None and getattr(actual_sparse, "indices", []):
                    raise RuntimeError(f"Unexpected sparse vector for point {original.id}")

            processed += len(points)
            print(f"Verified {processed}/{source_count} points", flush=True)

        if offset is None:
            break

    if (
        processed != source_count
        or client.count(collection_name=source, exact=True).count != source_count
        or client.count(collection_name=target, exact=True).count != source_count
    ):
        raise RuntimeError("Source/target counts differ. Hybrid index was NOT published.")

    publish_hybrid_collection(client, source)
    print(f"\nLegacy collection preserved: {source}")
    print(f"Hybrid collection: {target}")
    print(f"Published alias: {alias}")
    print(f"Verified points: {processed}; empty sparse vectors: {empty_sparse}")
    print("Activate QDRANT_RETRIEVAL_MODE=hybrid or hybrid_dense before restarting the backend.")
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-collection", required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Confirm that all writers using the source/target are stopped.",
    )
    args = parser.parse_args()
    if not args.offline:
        parser.error("--offline is required; stop the backend and all ingestion jobs first.")
    if not 1 <= args.batch_size <= 1000:
        parser.error("--batch-size must be between 1 and 1000.")

    client = get_shared_qdrant_client()
    try:
        migrate_collection(
            client,
            args.source_collection,
            sparse_provider=get_sparse_embedding_provider(),
            expected_count=args.expected_count,
            batch_size=args.batch_size,
            resume=args.resume,
        )
    finally:
        close_shared_qdrant_client()


if __name__ == "__main__":
    main()
