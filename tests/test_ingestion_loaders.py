from pathlib import Path

import pymupdf
import pytest
from docx import Document as WordDocument
from langchain_core.documents import Document
from PIL import Image
from pytesseract.pytesseract import TesseractNotFoundError

from backend.app.core.exceptions import (
    DocumentNotFoundError,
    DocumentParsingError,
    UnsupportedDocumentTypeError,
)
from backend.app.ingestion.loaders import (
    CSVDocumentLoader,
    DOCXDocumentLoader,
    HTMLDocumentLoader,
    ImageDocumentLoader,
    PDFDocumentLoader,
    TextDocumentLoader,
)
from backend.app.ingestion.ocr import extract_text_from_image
from backend.app.ingestion.parsers import (
    PDFDocumentParser,
    TextDocumentParser,
)
from backend.app.ingestion.processors.chunker import DocumentChunker


def test_text_loader_and_parser_preserve_source_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "notes.md"
    source.write_bytes(b"First line\r\nSecond line")

    loaded = TextDocumentLoader().load(source)
    parsed = TextDocumentParser().parse(loaded)

    assert len(parsed) == 1
    assert parsed[0].page_content == "First line\nSecond line"
    assert parsed[0].metadata["file_type"] == "md"
    assert parsed[0].metadata["page_number"] == 1
    assert parsed[0].metadata["parser"] == "text"
    assert parsed[0].metadata["content_length"] == 22


def test_csv_loader_returns_row_documents_with_row_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "people.csv"
    source.write_text(
        "name,city\nAda,London\nGrace,Arlington\n",
        encoding="utf-8",
    )

    loaded = CSVDocumentLoader().load(source)
    parsed = TextDocumentParser().parse(loaded)

    assert len(parsed) == 2
    assert "name: Ada" in parsed[0].page_content
    assert parsed[0].metadata["file_type"] == "csv"
    assert parsed[0].metadata["page_number"] == 1
    assert parsed[0].metadata["row_number"] == 1
    assert parsed[0].metadata["column_names"] == ["name", "city"]
    assert parsed[1].metadata["page_number"] == 2

    chunks = DocumentChunker(
        chunk_size=12,
        chunk_overlap=0,
    ).split(parsed)
    assert chunks
    assert all(
        chunk.metadata["column_names"] == ["name", "city"]
        and chunk.metadata["row_number"] in (1, 2)
        for chunk in chunks
    )


def test_loader_rejects_missing_and_unsupported_sources(
    tmp_path: Path,
) -> None:
    with pytest.raises(DocumentNotFoundError):
        TextDocumentLoader().load(tmp_path / "missing.txt")

    unsupported = tmp_path / "notes.json"
    unsupported.write_text("{}", encoding="utf-8")
    with pytest.raises(UnsupportedDocumentTypeError):
        TextDocumentLoader().load(unsupported)


def test_docx_loader_extracts_paragraphs_and_table_rows(
    tmp_path: Path,
) -> None:
    source = tmp_path / "report.docx"
    word_document = WordDocument()
    word_document.add_paragraph("Quarterly report")
    table = word_document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Revenue"
    table.cell(1, 1).text = "$10"
    word_document.save(source)

    documents = DOCXDocumentLoader().load(source)

    assert len(documents) == 2
    assert documents[0].page_content == "Quarterly report"
    assert documents[1].page_content == "Metric: Revenue\nValue: $10"
    assert documents[1].metadata["source_type"] == "docx_table_row"
    assert documents[1].metadata["column_names"] == ["Metric", "Value"]
    assert TextDocumentParser().parse(documents)[1].metadata["extraction_method"] == "python-docx"


def test_html_loader_removes_scripts_and_preserves_table_context(
    tmp_path: Path,
) -> None:
    source = tmp_path / "report.html"
    source.write_text(
        (
            "<html><head><title>Report</title>"
            "<script>do not ingest</script></head><body>"
            "<main><h1>Summary</h1><p>Useful content</p></main>"
            "<table><tr><th>Name</th><th>City</th></tr>"
            "<tr><td>Ada</td><td>London</td></tr></table>"
            "</body></html>"
        ),
        encoding="utf-8",
    )

    documents = HTMLDocumentLoader().load(source)
    page_document = next(
        document for document in documents if document.metadata["source_type"] == "html_page"
    )
    table_document = next(
        document for document in documents if document.metadata["source_type"] == "html_table_row"
    )

    assert "Useful content" in page_document.page_content
    assert "do not ingest" not in page_document.page_content
    assert "Name: Ada" in table_document.page_content
    assert table_document.metadata["column_names"] == ["Name", "City"]
    assert table_document.metadata["page_title"] == "Report"


def test_image_loader_uses_ocr_and_records_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "label.png"
    Image.new("RGB", (20, 10), color="white").save(source)
    monkeypatch.setattr(
        "backend.app.ingestion.loaders.image_loader.extract_text_from_image",
        lambda image, source: "Sample label",
    )

    documents = ImageDocumentLoader().load(source)

    assert documents[0].page_content == "Sample label"
    assert documents[0].metadata["source_type"] == "image"
    assert documents[0].metadata["extraction_method"] == "tesseract_ocr"
    assert documents[0].metadata["ocr_used"] is True
    assert documents[0].metadata["image_width"] == 20


def test_pdf_loader_ocr_fallback_records_page_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "scanned.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(source)
    pdf.close()

    class FakePDFLoader:
        def __init__(self, path: str) -> None:
            self.path = path

        def load(self) -> list[Document]:
            return [Document(page_content="", metadata={"page": 0})]

    monkeypatch.setattr(
        "backend.app.ingestion.loaders.pdf_loader.PyPDFLoader",
        FakePDFLoader,
    )
    monkeypatch.setattr(
        "backend.app.ingestion.loaders.pdf_loader.extract_text_from_image",
        lambda image, source: "Recognized scan",
    )

    documents = PDFDocumentLoader().load(source)

    assert documents[0].page_content == "Recognized scan"
    assert documents[0].metadata["page_number"] == 1
    assert documents[0].metadata["extraction_method"] == "tesseract_ocr"
    assert documents[0].metadata["ocr_used"] is True
    parsed = PDFDocumentParser().parse(documents)
    assert parsed[0].metadata["extraction_method"] == "tesseract_ocr"


def test_missing_tesseract_reports_installation_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = Image.new("RGB", (2, 2), color="white")

    def fail_ocr(
        image: Image.Image,
        *,
        lang: str,
        timeout: int,
    ) -> str:
        raise TesseractNotFoundError()

    monkeypatch.setattr(
        "backend.app.ingestion.ocr.pytesseract.image_to_string",
        fail_ocr,
    )

    with pytest.raises(
        DocumentParsingError,
        match="Tesseract OCR was not found",
    ):
        extract_text_from_image(image, source="scan.png")
    image.close()
