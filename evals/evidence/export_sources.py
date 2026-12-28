"""Export only the benchmark's supporting chunks, without loading embedding models."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from evals.dataset import DATASET_PATH, load_retrieval_dataset

LEGACY = "nexus_1205cf58328c1fda17a1f4a8594ad202"
SCOPE = dict(organization_id="eval-org", user_id="eval-user",
             knowledge_base_id="erb-1132-42-BAAI-bge-m3-1500-200")
DEFAULT = Path("evals/data/docs/evidence_sources.zip")


def extract(client, name, wanted, count=9535):
    if not client.collection_exists(name):
        raise ValueError(f"Missing collection {name}")
    if client.count(collection_name=name, exact=True).count != count:
        raise ValueError("Unexpected point count for this benchmark snapshot")
    records = []
    offset = None
    seen = 0
    while True:
        points, offset = client.scroll(collection_name=name, offset=offset,
                                       limit=128, with_payload=True, with_vectors=False)
        for point in points:
            seen += 1
            payload = point.payload or {}
            meta = payload.get("metadata") or {}
            if any(meta.get(k) != v for k, v in SCOPE.items()):
                raise ValueError("Unexpected namespace, export stopped")
            doc = meta.get("document_id")
            if doc not in wanted:
                continue
            content = payload.get("page_content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"Empty indexed text in {doc}")
            row = {k: meta.get(k) for k in ("document_id", "page_id", "page_number",
                                            "chunk_index", "start_index", "chunk_id")}
            records.append(dict(row, content=content))
        if offset is None:
            break
    if seen != count:
        raise ValueError("Incomplete Qdrant scan")
    missing = wanted - {row["document_id"] for row in records}
    if missing:
        raise ValueError(f"Missing {len(missing)} gold documents, e.g. {min(missing)}")
    return sorted(records, key=lambda r: (r["document_id"], str(r["page_id"]),
                                          str(r["chunk_index"]).zfill(10), str(r["chunk_id"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("data/qdrant"))
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if not (args.path / "meta.json").is_file():
        parser.error(f"Existing local Qdrant store not found at {args.path}")
    if args.output.exists():
        parser.error("Output exists. Choose another --output to keep the snapshot.")
    from qdrant_client import QdrantClient

    questions = load_retrieval_dataset()
    wanted = {doc for q in questions for doc in q.relevant_document_ids}
    name = LEGACY if args.legacy else LEGACY + "_hybrid_bm25_v1"
    client = QdrantClient(path=str(args.path))
    try:
        records = extract(client, name, wanted)
    finally:
        client.close()
    n = sum(type(r["start_index"]) is int and r["start_index"] >= 0 for r in records)
    manifest = dict(collection=name, questions=len(questions), documents=len(wanted),
                    chunks=len(records), valid_start_indices=n,
                    dataset_sha256=hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.writestr("sources.jsonl", "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    print(json.dumps(manifest, indent=2))
    print("Saved", args.output)


if __name__ == "__main__":
    main()
