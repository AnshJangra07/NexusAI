"""Opt-in corpus selection; the original Confluence benchmark stays the default."""
import hashlib
import json
import os
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
BASE_DATASET = DATA_DIR / "questions.jsonl"
BASE_COLLECTION = "nexus_1205cf58328c1fda17a1f4a8594ad202"
BASE_KB = "erb-1132-42-BAAI-bge-m3-1500-200"
BASE_POINTS = 9535
EMBEDDING_MODEL = "BAAI/bge-m3"
ORG = "eval-org"
USER = "eval-user"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collection_for(kb: str) -> str:
    return "nexus_" + sha256_bytes(f"{ORG}:{kb}:{EMBEDDING_MODEL}".encode())[:32]


def active_corpus() -> dict | None:
    raw = os.environ.get("EVAL_CORPUS_MANIFEST")
    if not raw:
        return None
    path = Path(raw).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    kb = manifest.get("knowledge_base_id", "")
    dataset = path.parent / "questions.jsonl"
    if (
        manifest.get("schema_version") != 1
        or not re.fullmatch(r"erb-multisource-[0-9a-f]{16}", kb)
        or manifest.get("collection") != collection_for(kb)
        or manifest.get("organization_id") != ORG
        or manifest.get("user_id") != USER
        or manifest.get("embedding_model") != EMBEDDING_MODEL
        or manifest.get("dimension") != 1024
        or not isinstance(manifest.get("point_count"), int)
        or manifest["point_count"] <= BASE_POINTS
        or manifest.get("dataset_sha256") != sha256_bytes(dataset.read_bytes())
    ):
        raise ValueError(f"Invalid multisource manifest: {path}")
    return {**manifest, "dataset_path": dataset}
