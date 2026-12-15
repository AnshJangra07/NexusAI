from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

from backend.app.core.exceptions import AppError, DocumentParsingError
from backend.app.core.logging import get_logger
from backend.app.ingestion.loaders.base import BaseDocumentLoader


logger = get_logger(__name__)


class TextDocumentLoader(BaseDocumentLoader):
    """Load UTF-8 text and Markdown files as LangChain documents."""

    supported_extensions = {".txt", ".md", ".markdown"}

    def load(self, source: Path) -> list[Document]:
        source = self.validate_source(source, self.supported_extensions)
        logger.info("text_loading_started", filename=source.name)

        try:
            documents = TextLoader(
                str(source),
                encoding="utf-8",
            ).load()
            if not documents:
                raise DocumentParsingError(
                    message="No text could be extracted from the file.",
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

        self.add_source_metadata(
            documents,
            source,
            source.suffix.lower().lstrip("."),
        )
        for document in documents:
            document.metadata.update(
                {
                    "source_type": "text_file",
                    "extraction_method": "langchain_textloader",
                }
            )

        logger.info(
            "text_loading_completed",
            filename=source.name,
            document_count=len(documents),
        )
        return documents