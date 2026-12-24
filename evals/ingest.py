"""Chunk the subset with NexusAI's own chunker and index it.

uv run python -m evals.ingest
"""

from langchain_core.documents import Document

from backend.app.ingestion.processors.chunker import DocumentChunker
from evals.config import DOCS_DIR, get_eval_store

BATCH_SIZE = 128


def main() -> None:
    paths = sorted(DOCS_DIR.glob("*.txt"))
    if not paths:
        raise SystemExit("No documents. Run: python -m evals.prepare_data")

    documents = [
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"document_id": path.name.split("__", 1)[0], "filename": path.name},
        )
        for path in paths
    ]
    chunks = DocumentChunker().split(documents)
    store = get_eval_store()
    print(f"{len(documents)} documents -> {len(chunks)} chunks")

    for start in range(0, len(chunks), BATCH_SIZE):
        store.add_documents(chunks[start : start + BATCH_SIZE])
        print(f"indexed {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}", flush=True)


if __name__ == "__main__":
    main()
