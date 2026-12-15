import csv
from pathlib import Path

from langchain_community.document_loaders import CSVLoader
from langchain_core.documents import Document

from backend.app.core.exceptions import AppError, DocumentParsingError
from backend.app.core.logging import get_logger
from backend.app.ingestion.loaders.base import BaseDocumentLoader


logger = get_logger(__name__)


class CSVDocumentLoader(BaseDocumentLoader):
    """Load CSV rows as individual LangChain documents."""

    supported_extensions = {".csv"}

    def load(self, source: Path) -> list[Document]:
        source = self.validate_source(source, self.supported_extensions)
        logger.info("csv_loading_started", filename=source.name)

        try:
            with source.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:
                column_names = next(csv.reader(file), [])

            documents = CSVLoader(
                str(source),
                encoding="utf-8-sig",
            ).load()
            if not documents:
                raise DocumentParsingError(
                    message="No rows could be extracted from the CSV file.",
                    details={"path": str(source)},
                )
        except AppError:
            raise
        except Exception as exc:
            raise DocumentParsingError(
                details={
                    "path": str(source),
                    "error_type": type(exc).__name__,
                }
            ) from exc

        self.add_source_metadata(documents, source, "csv")
        for index, document in enumerate(documents, start=1):
            source_row = document.metadata.get("row")
            row_number = (
                source_row + 1
                if isinstance(source_row, int)
                else index
            )
            document.metadata.update(
                {
                    "source_type": "csv_row",
                    "extraction_method": "langchain_csvloader",
                    "row_number": row_number,
                    "column_names": column_names,
                }
            )

        logger.info(
            "csv_loading_completed",
            filename=source.name,
            row_count=len(documents),
        )
        return documents
