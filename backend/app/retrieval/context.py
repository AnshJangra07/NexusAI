from __future__ import annotations

import textwrap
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

def build_source_spans(
    chunks: Sequence[RetrievedChunk], *, width: int, include_page: bool = False,
) -> tuple[list[dict], dict[str, dict[str, str]]]:
    """Stable, contiguous evidence spans shared by both diagnostic nodes."""
    sources, span_map = [], {}
    for chunk in chunks:
        spans = []
        for index, passage in enumerate(textwrap.wrap(
            " ".join(chunk.content.split()), width=width,
            break_long_words=False, break_on_hyphens=False,
        ), 1):
            span_id = f"{chunk.citation_id}.P{index}"
            spans.append({"id": span_id, "text": passage})
            span_map[span_id] = {
                "citation_id": chunk.citation_id, "span_id": span_id, "quote": passage,
            }
        source = {
            "citation_id": chunk.citation_id, "document_id": chunk.document_id,
            "filename": chunk.filename,
        }
        if include_page:
            source["page_number"] = chunk.page_number
        sources.append({**source, "spans": spans})
    return sources, span_map
