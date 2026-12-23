import pytest
from langchain_core.documents import Document

from backend.app.core.exceptions import DocumentParsingError
from backend.app.ingestion.processors.text_cleaner import TextCleaner


def test_text_cleaner_normalizes_whitespace_and_preserves_metadata() -> None:
    cleaned = TextCleaner().clean(
        [
            Document(
                page_content="  A\t  sample\u00a0text. \n\n\nNext line. ",
                metadata={"page_number": 3},
            )
        ]
    )

    assert cleaned[0].page_content == "A sample text.\n\nNext line."
    assert cleaned[0].metadata["page_number"] == 3
    assert cleaned[0].metadata["text_cleaned"] is True
    assert cleaned[0].metadata["original_content_length"] > 0


def test_text_cleaner_rejects_empty_documents() -> None:
    with pytest.raises(DocumentParsingError):
        TextCleaner().clean([])


def test_text_cleaner_rejects_all_empty_pages() -> None:
    with pytest.raises(DocumentParsingError):
        TextCleaner().clean([Document(page_content=" \n ", metadata={})])
