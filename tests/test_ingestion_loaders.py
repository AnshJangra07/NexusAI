import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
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


class TextAndCSVIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_text_loader_and_parser_preserve_source_metadata(self) -> None:
        source = self.directory / "notes.md"
        source.write_bytes(b"First line\r\nSecond line")

        loaded = TextDocumentLoader().load(source)
        parsed = TextDocumentParser().parse(loaded)

        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].page_content, "First line\nSecond line")
        self.assertEqual(parsed[0].metadata["file_type"], "md")
        self.assertEqual(parsed[0].metadata["page_number"], 1)
        self.assertEqual(parsed[0].metadata["parser"], "text")
        self.assertEqual(parsed[0].metadata["content_length"], 22)

    def test_csv_loader_returns_row_documents_with_row_metadata(self) -> None:
        source = self.directory / "people.csv"
        source.write_text(
            "name,city\nAda,London\nGrace,Arlington\n",
            encoding="utf-8",
        )

        loaded = CSVDocumentLoader().load(source)
        parsed = TextDocumentParser().parse(loaded)

        self.assertEqual(len(parsed), 2)
        self.assertIn("name: Ada", parsed[0].page_content)
        self.assertEqual(parsed[0].metadata["file_type"], "csv")
        self.assertEqual(parsed[0].metadata["page_number"], 1)
        self.assertEqual(parsed[0].metadata["row_number"], 1)
        self.assertEqual(
            parsed[0].metadata["column_names"],
            ["name", "city"],
        )
        self.assertEqual(parsed[1].metadata["page_number"], 2)

        chunks = DocumentChunker(
            chunk_size=12,
            chunk_overlap=0,
        ).split(parsed)
        self.assertTrue(chunks)
        self.assertTrue(
            all(
                chunk.metadata["column_names"] == ["name", "city"]
                and chunk.metadata["row_number"] in (1, 2)
                for chunk in chunks
            )
        )

    def test_loader_rejects_missing_and_unsupported_sources(self) -> None:
        with self.assertRaises(DocumentNotFoundError):
            TextDocumentLoader().load(self.directory / "missing.txt")

        unsupported = self.directory / "notes.json"
        unsupported.write_text("{}", encoding="utf-8")
        with self.assertRaises(UnsupportedDocumentTypeError):
            TextDocumentLoader().load(unsupported)

    def test_docx_loader_extracts_paragraphs_and_table_rows(self) -> None:
        source = self.directory / "report.docx"
        word_document = WordDocument()
        word_document.add_paragraph("Quarterly report")
        table = word_document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Metric"
        table.cell(0, 1).text = "Value"
        table.cell(1, 0).text = "Revenue"
        table.cell(1, 1).text = "$10"
        word_document.save(source)

        documents = DOCXDocumentLoader().load(source)

        self.assertEqual(len(documents), 2)
        self.assertEqual(documents[0].page_content, "Quarterly report")
        self.assertEqual(
            documents[1].page_content,
            "Metric: Revenue\nValue: $10",
        )
        self.assertEqual(
            documents[1].metadata["source_type"],
            "docx_table_row",
        )
        self.assertEqual(
            documents[1].metadata["column_names"],
            ["Metric", "Value"],
        )
        self.assertEqual(
            TextDocumentParser().parse(documents)[1].metadata[
                "extraction_method"
            ],
            "python-docx",
        )

    def test_html_loader_removes_scripts_and_preserves_table_context(self) -> None:
        source = self.directory / "report.html"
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
            document
            for document in documents
            if document.metadata["source_type"] == "html_page"
        )
        table_document = next(
            document
            for document in documents
            if document.metadata["source_type"] == "html_table_row"
        )

        self.assertIn("Useful content", page_document.page_content)
        self.assertNotIn("do not ingest", page_document.page_content)
        self.assertIn("Name: Ada", table_document.page_content)
        self.assertEqual(
            table_document.metadata["column_names"],
            ["Name", "City"],
        )
        self.assertEqual(table_document.metadata["page_title"], "Report")

    def test_image_loader_uses_ocr_and_records_provenance(self) -> None:
        source = self.directory / "label.png"
        Image.new("RGB", (20, 10), color="white").save(source)

        with patch(
            "backend.app.ingestion.loaders.image_loader.extract_text_from_image",
            return_value="Sample label",
        ):
            documents = ImageDocumentLoader().load(source)

        self.assertEqual(documents[0].page_content, "Sample label")
        self.assertEqual(documents[0].metadata["source_type"], "image")
        self.assertEqual(
            documents[0].metadata["extraction_method"],
            "tesseract_ocr",
        )
        self.assertTrue(documents[0].metadata["ocr_used"])
        self.assertEqual(documents[0].metadata["image_width"], 20)

    def test_pdf_loader_ocr_fallback_records_page_provenance(self) -> None:
        source = self.directory / "scanned.pdf"
        pdf = pymupdf.open()
        pdf.new_page()
        pdf.save(source)
        pdf.close()

        with (
            patch(
                "backend.app.ingestion.loaders.pdf_loader.PyPDFLoader"
            ) as pdf_loader,
            patch(
                "backend.app.ingestion.loaders.pdf_loader.extract_text_from_image",
                return_value="Recognized scan",
            ),
        ):
            pdf_loader.return_value.load.return_value = [
                Document(page_content="", metadata={"page": 0})
            ]
            documents = PDFDocumentLoader().load(source)

        self.assertEqual(documents[0].page_content, "Recognized scan")
        self.assertEqual(documents[0].metadata["page_number"], 1)
        self.assertEqual(
            documents[0].metadata["extraction_method"],
            "tesseract_ocr",
        )
        self.assertTrue(documents[0].metadata["ocr_used"])
        parsed = PDFDocumentParser().parse(documents)
        self.assertEqual(
            parsed[0].metadata["extraction_method"],
            "tesseract_ocr",
        )

    def test_missing_tesseract_reports_installation_guidance(self) -> None:
        image = Image.new("RGB", (2, 2), color="white")
        try:
            with patch(
                "backend.app.ingestion.ocr.pytesseract.image_to_string",
                side_effect=TesseractNotFoundError(),
            ):
                with self.assertRaisesRegex(
                    DocumentParsingError,
                    "Tesseract OCR was not found",
                ):
                    extract_text_from_image(image, source="scan.png")
        finally:
            image.close()


if __name__ == "__main__":
    unittest.main()
