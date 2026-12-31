"""Create an isolated, resumable Confluence + Jira + GitHub benchmark.

Downloads only the three relevant source slices from the official v1.0.0
release; reuses all original hybrid vectors; embeds only additional documents.
Gold document IDs determine the offline sample, never the retrieval query.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from evals.corpus import (
    BASE_COLLECTION, BASE_DATASET, BASE_KB, BASE_POINTS, DATA_DIR,
    EMBEDDING_MODEL, ORG, USER, collection_for, sha256_bytes,
)

REPO = "onyx-dot-app/EnterpriseRAG-Bench"
TAG = "v1.0.0"
SOURCES = {"confluence", "jira", "github"}
SEED = 42
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
BATCH = 64
DOC_ID = re.compile(r"^(dsid_[0-9a-f]{32})(?=[_.-]|$)")
OUTPUT = DATA_DIR / "multisource_v1"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def write_atomic(path: Path, data: bytes) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def download(url: str, path: Path, size: int | None = None,
             digest: str | None = None) -> Path:
    def valid(p: Path) -> bool:
        if not p.is_file() or (size is not None and p.stat().st_size != size):
            return False
        if digest and digest.startswith("sha256:"):
            with p.open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest() == digest[7:]
        return True

    if valid(path):
        return path
    print(f"Downloading {path.name}...", flush=True)
    part = path.with_suffix(path.suffix + ".part")
    with urlopen(Request(url, headers={"User-Agent": "NexusAI-eval"}), timeout=120) as r:
        with part.open("wb") as f:
            shutil.copyfileobj(r, f)
    if not valid(part):
        raise RuntimeError(f"Invalid download: {path.name}")
    part.replace(path)
    return path


def fetch_release(cache: Path) -> tuple[Path, dict[str, list[Path]]]:
    cache.mkdir(parents=True, exist_ok=True)
    inventory = cache / "release_assets.json"
    if not inventory.exists():
        def api(endpoint: str):
            req = Request("https://api.github.com/" + endpoint, headers={
                "User-Agent": "NexusAI-eval", "Accept": "application/vnd.github+json"
            })
            with urlopen(req, timeout=60) as r:
                return json.load(r)

        release = api(f"repos/{REPO}/releases/tags/{TAG}")
        assets = []
        page = 1
        while True:
            batch = api(f"repos/{REPO}/releases/{release['id']}/assets?per_page=100&page={page}")
            assets.extend(batch)
            if len(batch) < 100:
                break
            page += 1
        write_atomic(inventory, json.dumps(assets).encode())
    assets = json.loads(inventory.read_text(encoding="utf-8"))
    archives = {source: [] for source in SOURCES}
    questions = None
    for asset in assets:
        name = asset["name"]
        match = re.fullmatch(r"(confluence|jira|github)_slice_\d+\.zip", name)
        if match or name == "questions.jsonl":
            path = download(asset["browser_download_url"], cache / name,
                            asset["size"], asset.get("digest"))
            if match:
                archives[match[1]].append(path)
            else:
                questions = path
    if questions is None:
        questions = download(
            f"https://raw.githubusercontent.com/{REPO}/{TAG}/questions.jsonl",
            cache / "questions.jsonl",
        )
    if any(not paths for paths in archives.values()):
        raise RuntimeError("The release is missing one or more required source archives.")
    return questions, archives


def select_questions(upstream: list[dict], original: list[dict]) -> list[dict]:
    if len(upstream) != 500 or len({r["question_id"] for r in upstream}) != 500:
        raise ValueError("Expected the official 500 unique questions.")
    selected = {}
    for row in upstream:
        if row["question_type"] == "info_not_found":
            selected[row["question_id"]] = row
        elif (row["expected_doc_ids"] and row["source_types"]
              and set(row["source_types"]) <= SOURCES):
            selected[row["question_id"]] = row
    # Preserve the existing Confluence questions/labels verbatim.
    for row in original:
        selected[row["question_id"]] = row
    return [selected[qid] for qid in sorted(selected)]


def sample_ids(ids: set[str], required: set[str], *, limit: int) -> list[str]:
    if not required <= ids:
        raise ValueError("Gold documents missing from source inventory.")
    if len(required) > limit:
        raise ValueError(f"Document limit {limit} is below {len(required)} required gold docs.")
    distractors = sorted(ids - required, key=lambda d: (sha256_bytes(f"{SEED}:{d}".encode()), d))
    return sorted(required) + distractors[:limit - len(required)]


def register_member(inventory, source_ids, source, archive, member) -> bool:
    """Group repeated document IDs; count each logical document only once."""
    name = Path(member.filename).name
    match = DOC_ID.match(name)
    if member.is_dir() or not name.lower().endswith(".txt") or not match:
        return False
    doc_id = match[1]
    duplicate = doc_id in inventory
    if not duplicate:
        inventory[doc_id] = []
        # The first occurrence (sorted source/slice order) owns the count.
        source_ids[source].add(doc_id)
    inventory[doc_id].append((source, archive, member))
    return duplicate


def document_versions(entries):
    """Collapse exact text duplicates, preserving different text under one doc ID."""
    seen = set()
    for source, archive, member in entries:
        content = archive.read(member).decode("utf-8-sig").replace("\r\n", "\n").strip()
        digest = sha256_bytes(content.encode("utf-8"))
        if not content or digest in seen:
            continue
        seen.add(digest)
        yield source, member, content


def pages(client, name: str, *, vectors: bool = False):
    offset = None
    while True:
        points, offset = client.scroll(collection_name=name, limit=BATCH, offset=offset,
                                       with_payload=True, with_vectors=vectors)
        yield from points
        if offset is None:
            return


def checked_metadata(point, kb: str) -> dict:
    payload = point.payload or {}
    meta = payload.get("metadata") or {}
    if (any(meta.get(k) != v for k, v in {
            "organization_id": ORG, "user_id": USER, "knowledge_base_id": kb
        }.items()) or not meta.get("document_id") or not meta.get("chunk_id")
            or not isinstance(payload.get("page_content"), str)
            or not payload["page_content"].strip()):
        raise RuntimeError(f"Invalid evaluation point: {point.id}")
    return meta


def run(limit: int) -> None:
    # Import backend only in the indexing process. Dataset planning is pure Python.
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from qdrant_client import models
    from backend.app.core.config import settings
    from backend.app.embeddings.factory import get_embedding_provider
    from backend.app.vectorstores.hybrid_schema import (
        DENSE_VECTOR, collection_dimension, create_hybrid_collection,
        hybrid_collection_name, hybrid_data_name, publish_hybrid_collection,
    )
    from backend.app.vectorstores.qdrant_store import (
        QdrantVectorStore, get_shared_qdrant_client, close_shared_qdrant_client,
    )

    if (settings.qdrant_url or settings.vector_store_provider != "qdrant"
            or settings.qdrant_retrieval_mode != "hybrid"
            or settings.embedding_provider != "huggingface"):
        raise RuntimeError("Use the existing local Qdrant / Hugging Face / hybrid setup.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    src = hybrid_collection_name(BASE_COLLECTION)
    client = get_shared_qdrant_client()
    try:
        if (not client.collection_exists(src)
                or client.count(collection_name=src, exact=True).count != BASE_POINTS
                or collection_dimension(client, src, hybrid=True) != 1024):
            raise RuntimeError("Original Confluence hybrid index did not pass verification.")
        old_ids = set()
        old_chunks = {}
        for point in pages(client, src):
            meta = checked_metadata(point, BASE_KB)
            old_ids.add(meta["document_id"])
            if meta["chunk_id"] in old_chunks:
                raise RuntimeError("Duplicate original chunk ID.")
            old_chunks[meta["chunk_id"]] = sha256_bytes(point.payload["page_content"].encode())
        if len(old_chunks) != BASE_POINTS or len(old_ids) != 1132:
            raise RuntimeError("Original Confluence document/chunk count mismatch.")
        print(f"Verified {len(old_ids)} existing Confluence documents / {BASE_POINTS} chunks.")

        upstream_path, archives = fetch_release(OUTPUT / "archives")
        questions = select_questions(jsonl(upstream_path), jsonl(BASE_DATASET))
        required = {doc for row in questions for doc in row["expected_doc_ids"]}
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True)
        documents = []
        selected_ids = set(old_ids)
        counts = Counter({"confluence": len(old_ids)})
        with ExitStack() as stack:
            inventory = {}
            source_ids = {s: set() for s in SOURCES}
            duplicate_entries = 0
            additional_versions = 0
            for source, paths in sorted(archives.items()):
                for path in sorted(paths):
                    archive = stack.enter_context(ZipFile(path))
                    for member in archive.infolist():
                        duplicate_entries += register_member(
                            inventory, source_ids, source, archive, member)
            print(f"Archive inventory: {len(inventory)} unique documents; "
                  f"{duplicate_entries} repeated IDs grouped.", flush=True)
            missing = required - old_ids - set(inventory)
            if missing:
                raise RuntimeError(f"Missing {len(missing)} benchmark gold documents: {sorted(missing)[:10]}")

            for source in sorted(SOURCES):
                ids = source_ids[source] - old_ids
                must_include = required & ids
                chosen = (sorted(must_include) if source == "confluence"
                          else sample_ids(ids, must_include, limit=limit))
                for doc_id in chosen:
                    chunk_index = 0
                    version_count = 0
                    for version_source, member, content in document_versions(inventory[doc_id]):
                        version_count += 1
                        chunks = splitter.create_documents(
                            [content], metadatas=[{"document_id": doc_id,
                                                  "filename": Path(member.filename).name,
                                                  "source_type": version_source}])
                        for doc in chunks:
                            doc.metadata["chunk_id"] = sha256_bytes(
                                f"{doc_id}:{chunk_index}:{doc.page_content}".encode())
                            chunk_index += 1
                            documents.append(doc)
                    if chunk_index == 0:
                        raise RuntimeError(f"Empty source document {doc_id}")
                    additional_versions += max(0, version_count - 1)
                    selected_ids.add(doc_id)
                    counts[source] += 1

        print(f"Preserved {additional_versions} distinct additional versions of "
              "selected new documents; existing Confluence vectors stay unchanged.")
        if not required <= selected_ids:
            raise RuntimeError("Not all selected questions have full gold document coverage.")
        dataset_bytes = "".join(json.dumps(q, ensure_ascii=False) + "\n"
                                for q in questions).encode("utf-8")
        plan = {
            "release": TAG, "seed": SEED, "documents_per_new_source": limit,
            "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
            "dataset_sha256": sha256_bytes(dataset_bytes),
            "old_chunks_sha256": sha256_bytes(json.dumps(old_chunks, sort_keys=True).encode()),
            "new_chunks_sha256": sha256_bytes(json.dumps(
                [d.metadata for d in documents], sort_keys=True).encode()),
        }
        kb = "erb-multisource-" + sha256_bytes(json.dumps(plan, sort_keys=True).encode())[:16]
        manifest_path = OUTPUT / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text())["knowledge_base_id"] != kb:
            raise RuntimeError("A different multisource corpus is already saved. Preserve it before changing the sample.")
        expected_count = BASE_POINTS + len(documents)
        print(f"Corpus plan: {dict(counts)} | {len(questions)} questions | {expected_count} chunks")
        provider = get_embedding_provider()
        if provider.model_name != EMBEDDING_MODEL:
            raise RuntimeError("Expected the original BGE-M3 embedding model.")
        store = QdrantVectorStore(provider, organization_id=ORG, user_id=USER,
                                  knowledge_base_id=kb)
        base = collection_for(kb)
        alias, target = hybrid_collection_name(base), hybrid_data_name(base)
        if store.collection_name != alias or base == BASE_COLLECTION:
            raise RuntimeError("Unexpected target namespace.")
        published = client.collection_exists(alias)
        if not client.collection_exists(target):
            if published or client.collection_exists(base):
                raise RuntimeError("Unexpected pre-existing collection.")
            create_hybrid_collection(client, target, 1024)
        if collection_dimension(client, target, hybrid=True) != 1024:
            raise RuntimeError("Target vector schema mismatch.")
        # Only the unpublished physical collection receives writes.
        store.collection_name = target
        store._dimension = 1024
        store._collection_ready = True

        expected_content = {
            store._create_vector_id(c): digest for c, digest in old_chunks.items()
        }
        expected_content.update({
            store._create_vector_id(d.metadata["chunk_id"]):
            sha256_bytes(d.page_content.strip().encode()) for d in documents
        })
        expected_ids = set(expected_content)
        if len(expected_ids) != expected_count:
            raise RuntimeError("Duplicate target chunk IDs.")
        existing = set()
        for point in pages(client, target):
            meta = checked_metadata(point, kb)
            pid = str(point.id)
            if (pid not in expected_ids or pid != store._create_vector_id(meta["chunk_id"])
                    or sha256_bytes(point.payload["page_content"].encode()) != expected_content[pid]):
                raise RuntimeError("Unexpected point in staging collection.")
            existing.add(pid)
        if published and existing != expected_ids:
            raise RuntimeError("Published corpus is incomplete; refusing further writes.")

        if not published:
            copied = []
            for point in pages(client, src, vectors=True):
                meta = checked_metadata(point, BASE_KB)
                pid = store._create_vector_id(meta["chunk_id"])
                if pid in existing:
                    continue
                if (not isinstance(point.vector, dict)
                        or len(point.vector.get(DENSE_VECTOR, [])) != 1024):
                    raise RuntimeError("Invalid original hybrid vector.")
                payload = {**point.payload, "metadata": {
                    **meta, "knowledge_base_id": kb, "source_type": "confluence"}}
                copied.append(models.PointStruct(id=pid, vector=point.vector, payload=payload))
                if len(copied) == BATCH:
                    client.upsert(collection_name=target, points=copied, wait=True)
                    copied = []
            if copied:
                client.upsert(collection_name=target, points=copied, wait=True)
            pending = [d for d in documents if store._create_vector_id(d.metadata["chunk_id"]) not in existing]
            print(f"Original vectors copied/reused; {len(pending)} new chunks to embed.", flush=True)
            for i in range(0, len(pending), BATCH):
                store.add_documents(pending[i:i+BATCH])
                print(f"Embedded {min(i+BATCH, len(pending))}/{len(pending)} new chunks", flush=True)

        verified_ids = set()
        verified_docs = set()
        for point in pages(client, target):
            meta = checked_metadata(point, kb)
            pid = str(point.id)
            if (pid != store._create_vector_id(meta["chunk_id"])
                    or expected_content.get(pid) != sha256_bytes(point.payload["page_content"].encode())):
                raise RuntimeError("Point identifier or content mismatch.")
            verified_ids.add(pid)
            verified_docs.add(meta["document_id"])
        if (verified_ids != expected_ids or verified_docs != selected_ids
                or client.count(collection_name=target, exact=True).count != expected_count
                or client.count(collection_name=src, exact=True).count != BASE_POINTS):
            raise RuntimeError("Verification failed; no new manifest published.")
        if not published:
            publish_hybrid_collection(client, base)
        aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
        if (aliases.get(alias) != target
                or client.count(collection_name=alias, exact=True).count != expected_count):
            raise RuntimeError("Published alias count mismatch.")

        manifest = {**plan, "schema_version": 1, "organization_id": ORG,
                    "user_id": USER, "knowledge_base_id": kb, "collection": base,
                    "embedding_model": EMBEDDING_MODEL, "dimension": 1024,
                    "point_count": expected_count, "document_counts": dict(counts),
                    "answerable": sum(q["question_type"] != "info_not_found" for q in questions),
                    "unanswerable": sum(q["question_type"] == "info_not_found" for q in questions),
                    "duplicate_archive_entries": duplicate_entries,
                    "additional_document_versions": additional_versions,
                    "sampled_not_full_benchmark": True}
        write_atomic(OUTPUT / "questions.jsonl", dataset_bytes)
        write_atomic(manifest_path, json.dumps(manifest, indent=2).encode())
        print(json.dumps(manifest, indent=2))
        print(f"Dataset coverage verified. Manifest: {manifest_path}")
    finally:
        close_shared_qdrant_client()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents-per-source", type=int, default=1000)
    parser.add_argument("--offline", action="store_true",
                        help="Confirm backend and other local Qdrant readers/writers are stopped.")
    args = parser.parse_args()
    if not args.offline or args.documents_per_source < 1:
        parser.error("Stop the backend, then pass --offline and a positive document limit.")
    run(args.documents_per_source)


if __name__ == "__main__":
    main()
