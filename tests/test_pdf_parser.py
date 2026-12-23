import pytest
from langchain_core.documents import Document

from backend.app.core.exceptions import DocumentParsingError
from backend.app.ingestion.loaders.pdf_loader import PDFDocumentLoader
from backend.app.ingestion.parsers.pdf_parser import PDFDocumentParser


def test_pdf_parser_normalizes_loaded_pages(sample_pdf) -> None:
    loaded = PDFDocumentLoader().load(sample_pdf)
    parsed = PDFDocumentParser().parse(loaded)

    assert len(parsed) == 2
    assert all(page.metadata["parser"] == "pypdf" for page in parsed)
    assert all(page.metadata["is_empty"] is False for page in parsed)
    assert parsed[0].metadata["content_length"] == len(parsed[0].page_content)


def test_pdf_parser_rejects_pages_without_text() -> None:
    with pytest.raises(DocumentParsingError):
        PDFDocumentParser().parse([Document(page_content=" \x00 ", metadata={"ocr_used": False})])
