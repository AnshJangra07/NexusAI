from langchain_core.documents import Document

from backend.app.core.exceptions import DocumentParsingError
from backend.app.core.logging import get_logger
from backend.app.ingestion.parsers.base import BaseDocumentParser


logger = get_logger(__name__)


class TextDocumentParser(BaseDocumentParser):
    """Normalize text extracted from text, Markdown, and CSV documents."""

    def parse(self, documents: list[Document]) -> list[Document]:
        if not documents:
            raise DocumentParsingError(
                message="No loaded text documents were provided."
            )

        parsed_documents: list[Document] = []
        empty_document_count = 0

        for position, document in enumerate(documents, start=1):
            if not isinstance(document, Document):
                raise DocumentParsingError(
                    message="An invalid document object was provided.",
                    details={"position": position},
                )

            text = (
                (document.page_content or "")
                .replace("\x00", "")
                .replace("\r\n", "\n")
                .replace("\r", "\n")
                .strip()
            )
            is_empty = not text
            empty_document_count += int(is_empty)

            metadata = dict(document.metadata)
            metadata.update(
                {
                    "parser": "text",
                    "content_length": len(text),
                    "is_empty": is_empty,
                }
            )
            parsed_documents.append(
                Document(page_content=text, metadata=metadata)
            )

        if empty_document_count == len(parsed_documents):
            raise DocumentParsingError(
                message="No extractable text was found in the documents.",
                details={
                    "document_count": len(parsed_documents),
                    "empty_document_count": empty_document_count,
                },
            )

        logger.info(
            "text_parsing_completed",
            document_count=len(parsed_documents),
            empty_document_count=empty_document_count,
        )
        return parsed_documents
