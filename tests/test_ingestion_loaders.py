import tempfile
import unittest
from pathlib import Path

from backend.app.core.exceptions import (
    DocumentNotFoundError,
    UnsupportedDocumentTypeError,
)
from backend.app.ingestion.loaders import (
    CSVDocumentLoader,
    TextDocumentLoader,
)
from backend.app.ingestion.parsers import TextDocumentParser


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
        self.assertEqual(parsed[1].metadata["page_number"], 2)

    def test_loader_rejects_missing_and_unsupported_sources(self) -> None:
        with self.assertRaises(DocumentNotFoundError):
            TextDocumentLoader().load(self.directory / "missing.txt")

        unsupported = self.directory / "notes.json"
        unsupported.write_text("{}", encoding="utf-8")
        with self.assertRaises(UnsupportedDocumentTypeError):
            TextDocumentLoader().load(unsupported)


if __name__ == "__main__":
    unittest.main()
