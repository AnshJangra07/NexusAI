"""Shared settings for the EnterpriseRAG-Bench (Confluence) evals."""

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DOCS_DIR = DATA_DIR / "docs"
QUESTIONS_PATH = DATA_DIR / "questions_confluence.jsonl"
MANIFEST_PATH = DATA_DIR / "manifest.json"
RESULTS_DIR = Path(__file__).parent / "results"


def get_eval_store():
    """Vector store in its own namespace, so app data is never mixed in."""
    import atexit
    import json

    from backend.app.core.config import settings
    from backend.app.embeddings.factory import get_embedding_provider
    from backend.app.vectorstores.factory import get_vector_store
    from backend.app.vectorstores.qdrant_store import close_shared_qdrant_client

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    settings_tag = f"erb-{manifest['documents']}-{manifest['seed']}"

    embeddings = get_embedding_provider()
    model_tag = embeddings.model_name.replace("/", "-")
    # close local Qdrant cleanly, before Python shuts down
    atexit.register(close_shared_qdrant_client)

    return get_vector_store(
        embeddings,
        organization_id="eval-org",
        user_id="eval-user",
        # model and chunk settings are in the name: changing them builds a fresh index
        knowledge_base_id=(
            f"{settings_tag}-{model_tag}-{settings.chunk_size}-{settings.chunk_overlap}"
        ),
    )
