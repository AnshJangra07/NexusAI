from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.app.retrieval.service import RetrievedChunk


def format_source_chunk(
    chunk: RetrievedChunk,
) -> str:
    header_parts = [
        f"[{chunk.citation_id}]",
    ]

    if chunk.filename:
        header_parts.append(f"file={chunk.filename}")

    if chunk.page_number is not None:
        header_parts.append(f"page={chunk.page_number}")

    if chunk.document_id:
        header_parts.append(f"document_id={chunk.document_id}")

    header = " | ".join(header_parts)
    return f"{header}\n{chunk.content}"


def build_source_context(
    chunks: Sequence[RetrievedChunk],
) -> str:
    return "\n\n".join(
        format_source_chunk(chunk)
        for chunk in chunks
    )
