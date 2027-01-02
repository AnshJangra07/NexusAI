"""Offline copy of the selected hybrid benchmark into a loopback Qdrant server."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from time import monotonic, sleep

from qdrant_client import QdrantClient, models

from backend.app.core.config import settings
from backend.app.vectorstores.hybrid_schema import (
    DENSE_VECTOR,
    INDEXING_THRESHOLD_KB,
    PAYLOAD_INDEX_FIELDS,
    SPARSE_VECTOR,
    collection_dimension,
    create_hybrid_collection,
    ensure_payload_indexes,
    hybrid_collection_name,
    hybrid_data_name,
    publish_hybrid_collection,
)
from evals.corpus import active_corpus
from evals.runners.prepare_multisource import checked_metadata

SERVER_URL = "http://127.0.0.1:6333"


def vectors_of(point, dimension):
    vectors = point.vector
    if not isinstance(vectors, dict) or set(vectors) - {DENSE_VECTOR, SPARSE_VECTOR}:
        raise RuntimeError(f"Unexpected vector schema for point {point.id}.")
    dense = vectors.get(DENSE_VECTOR)
    sparse = vectors.get(SPARSE_VECTOR)
    if not isinstance(dense, list) or len(dense) != dimension or not all(
        isfinite(v) for v in dense
    ):
        raise RuntimeError(f"Invalid dense vector for point {point.id}.")
    if sparse is not None and (
        not isinstance(sparse, models.SparseVector)
        or len(sparse.indices) != len(set(sparse.indices))
        or len(sparse.indices) != len(sparse.values)
        or not all(isfinite(v) for v in sparse.values)
    ):
        raise RuntimeError(f"Invalid sparse vector for point {point.id}.")
    return dense, dict(zip(sparse.indices, sparse.values, strict=True)) if sparse else {}


def verify_point(original, saved, dimension):
    if str(original.id) != str(saved.id) or original.payload != saved.payload:
        raise RuntimeError(f"Point identity or payload mismatch: {original.id}.")
    a, sparse_a = vectors_of(original, dimension)
    b, sparse_b = vectors_of(saved, dimension)
    if not all(isclose(x, y, rel_tol=1e-5, abs_tol=1e-6) for x, y in zip(a, b, strict=True)):
        raise RuntimeError(f"Dense vector mismatch: {original.id}.")
    if sparse_a.keys() != sparse_b.keys() or not all(
        isclose(v, sparse_b[k], rel_tol=1e-5, abs_tol=1e-6) for k, v in sparse_a.items()
    ):
        raise RuntimeError(f"Sparse vector mismatch: {original.id}.")


def copy_points(source, destination, alias, target, corpus, *, batch_size=128, published=False):
    """Never overwrite a point. Verify every copied or previously copied point."""
    expected = corpus["point_count"]
    dimension = corpus["dimension"]
    if source.count(alias, exact=True).count != expected:
        raise RuntimeError("Source point count differs from the manifest.")
    if destination.count(target, exact=True).count > expected:
        raise RuntimeError("Target contains unexpected points.")

    offset = None
    seen = set()
    while True:
        points, offset = source.scroll(
            alias, limit=batch_size, offset=offset, with_payload=True, with_vectors=True,
        )
        for point in points:
            checked_metadata(point, corpus["knowledge_base_id"])
            vectors_of(point, dimension)
            if str(point.id) in seen:
                raise RuntimeError("Duplicate point ID returned by source.")
            seen.add(str(point.id))
        if points:
            ids = [p.id for p in points]
            existing = {
                str(p.id): p for p in destination.retrieve(
                    target, ids=ids, with_payload=True, with_vectors=True,
                )
            }
            pending = []
            for p in points:
                if str(p.id) in existing:
                    verify_point(p, existing[str(p.id)], dimension)
                elif published:
                    raise RuntimeError("Published target has missing points; refusing writes.")
                else:
                    pending.append(models.PointStruct(id=p.id, vector=p.vector, payload=p.payload))
            if pending:
                destination.upsert(target, points=pending, wait=True)
                saved = {
                    str(p.id): p for p in destination.retrieve(
                        target, ids=[p.id for p in pending], with_payload=True, with_vectors=True,
                    )
                }
                for original in pending:
                    if str(original.id) not in saved:
                        raise RuntimeError(f"Missing copied point: {original.id}")
                    verify_point(original, saved[str(original.id)], dimension)
            print(f"Verified {len(seen)}/{expected} points", flush=True)
        if offset is None:
            break
    if (len(seen) != expected or source.count(alias, exact=True).count != expected
            or destination.count(target, exact=True).count != expected):
        raise RuntimeError("Point counts do not agree; alias was not published.")
    return len(seen)


def wait_for_index(client, target, timeout):
    deadline = monotonic() + timeout
    ready_samples = 0
    # Indexed vector counts are approximate and may include sparse vectors.
    while monotonic() < deadline:
        info = client.get_collection(target)
        print(
            f"Index: {info.status}; indexed_vectors_count={info.indexed_vectors_count}",
            flush=True,
        )
        if info.status == models.CollectionStatus.RED:
            raise RuntimeError("Qdrant reports a failed collection.")
        if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) > 0:
            ready_samples += 1
            if ready_samples >= 3:
                return info
        else:
            ready_samples = 0
        sleep(2)
    raise TimeoutError("Index not ready; rerun with --resume after Qdrant finishes optimization.")


def migrate(source, destination, corpus, *, resume=False, batch_size=128, m=16,
            ef_construct=128, timeout=600):
    base = corpus["collection"]
    alias, target = hybrid_collection_name(base), hybrid_data_name(base)
    source_aliases = {a.alias_name: a.collection_name for a in source.get_aliases().aliases}
    if source_aliases.get(alias) != target:
        raise RuntimeError("Source hybrid alias does not match its manifest.")
    dimension = corpus["dimension"]
    if (collection_dimension(source, alias, hybrid=True) != dimension
            or source.count(alias, exact=True).count != corpus["point_count"]):
        raise RuntimeError("Source collection schema/count differs from manifest.")

    aliases = {a.alias_name: a.collection_name for a in destination.get_aliases().aliases}
    published = alias in aliases
    if (target in aliases or destination.collection_exists(base)
            or (published and aliases[alias] != target)):
        raise RuntimeError("Target name collision; no server data will be overwritten.")
    if destination.collection_exists(alias) and not published:
        raise RuntimeError("Target alias name is already a physical collection.")
    if any(name != alias and physical == target for name, physical in aliases.items()):
        raise RuntimeError("Staging target already serves another alias.")
    if destination.collection_exists(target):
        if not resume:
            raise RuntimeError("Target exists. Use --resume; no points will be overwritten.")
    elif published:
        raise RuntimeError("Published target is missing.")
    else:
        create_hybrid_collection(destination, target, dimension, server=True, bulk=True,
                                 m=m, ef_construct=ef_construct)
    info = destination.get_collection(target)
    hnsw = info.config.hnsw_config
    if (collection_dimension(destination, target, hybrid=True) != dimension
            or hnsw.m != m or hnsw.ef_construct != ef_construct
            or hnsw.full_scan_threshold != INDEXING_THRESHOLD_KB):
        raise RuntimeError("Target vector/HNSW configuration differs; refusing changes.")
    if not published:
        ensure_payload_indexes(destination, target)
    schema = destination.get_collection(target).payload_schema
    if any(field not in schema or schema[field].data_type != models.PayloadSchemaType.KEYWORD
           for field in PAYLOAD_INDEX_FIELDS):
        raise RuntimeError("Required server payload indexes are missing.")

    count = copy_points(source, destination, alias, target, corpus,
                        batch_size=batch_size, published=published)
    if not published:
        if not destination.update_collection(
            target, optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=INDEXING_THRESHOLD_KB,
            ),
        ):
            raise RuntimeError("Could not enable indexing.")
    elif info.config.optimizer_config.indexing_threshold != INDEXING_THRESHOLD_KB:
        raise RuntimeError("Published collection indexing configuration does not match.")
    info = wait_for_index(destination, target, timeout)
    if not published:
        publish_hybrid_collection(destination, base)
    if destination.count(alias, exact=True).count != count:
        raise RuntimeError("Published alias count mismatch.")
    return {
        "collection": alias, "point_count": count, "dataset_sha256": corpus["dataset_sha256"],
        "m": m, "ef_construct": ef_construct, "indexing_threshold_kb": INDEXING_THRESHOLD_KB,
        "full_scan_threshold_kb": hnsw.full_scan_threshold,
        "indexed_vectors_count": info.indexed_vectors_count, "status": info.status.value,
        "payload_indexes": list(PAYLOAD_INDEX_FIELDS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construct", type=int, default=128)
    parser.add_argument("--index-timeout", type=int, default=600)
    args = parser.parse_args()
    if not (1 <= args.batch_size <= 512 and 4 <= args.m <= 64
            and args.m <= args.ef_construct <= 1024 and args.index_timeout > 0):
        parser.error("Invalid batch, HNSW or timeout parameters.")
    corpus = active_corpus()
    if corpus is None:
        raise RuntimeError("Set EVAL_CORPUS_MANIFEST to the multisource manifest first.")
    path = Path(settings.qdrant_path)
    if not path.is_dir() or not (path / "meta.json").is_file():
        raise RuntimeError("Existing local Qdrant directory not found. No new DB will be created.")
    # Explicit destination: never copy private documents to an arbitrary QDRANT_URL.
    destination = QdrantClient(url=SERVER_URL, timeout=60)
    try:
        destination.info()
        source = QdrantClient(path=str(path))
        try:
            report = migrate(
                source, destination, corpus, resume=args.resume, batch_size=args.batch_size,
                m=args.m, ef_construct=args.ef_construct, timeout=args.index_timeout,
            )
        finally:
            source.close()
    finally:
        destination.close()
    print(json.dumps(report, indent=2))
    print("Local database preserved. Set QDRANT_URL=http://127.0.0.1:6333 for evaluation.")


if __name__ == "__main__":
    main()
