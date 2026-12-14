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
            documents = CSVLoader(
                str(source),
                encoding="utf-8",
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
        logger.info(
            "csv_loading_completed",
            filename=source.name,
            row_count=len(documents),
        )
        return documents
