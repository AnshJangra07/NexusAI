from pathlib import Path

from docx import Document as WordDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document

from backend.app.core.exceptions import (
    AppError,
    DocumentParsingError,
)
from backend.app.core.logging import get_logger
from backend.app.ingestion.loaders.base import BaseDocumentLoader


logger = get_logger(__name__)


class DOCXDocumentLoader(BaseDocumentLoader):
    """Extract Word paragraphs and table rows with structural provenance."""

    supported_extensions = {".docx"}

    def load(self, source: Path) -> list[Document]:
        source = self.validate_source(source, self.supported_extensions)
        logger.info("docx_loading_started", filename=source.name)

        try:
            word_document = WordDocument(str(source))
            documents: list[Document] = []
            paragraph_index = 0
            table_index = 0

            for block_index, block in enumerate(
                word_document.iter_inner_content(),
                start=1,
            ):
                if isinstance(block, Paragraph):
                    paragraph_index += 1
                    text = block.text.strip()
                    if text:
                        documents.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source_type": "docx_paragraph",
                                    "extraction_method": "python-docx",
                                    "paragraph_index": paragraph_index,
                                    "block_index": block_index,
                                },
                            )
                        )
                elif isinstance(block, Table):
                    table_index += 1
                    documents.extend(
                        self._extract_table_rows(
                            block,
                            table_index=table_index,
                            block_index=block_index,
                        )
                    )
        except AppError:
            raise
        except Exception as exc:
            raise DocumentParsingError(
                message="The Word document could not be parsed.",
                details={
                    "path": str(source),
                    "error_type": type(exc).__name__,
                },
            ) from exc

        if not documents:
            raise DocumentParsingError(
                message="No paragraphs or table content were found in the DOCX.",
                details={"path": str(source)},
            )

        self.add_source_metadata(documents, source, "docx")
        logger.info(
            "docx_loading_completed",
            filename=source.name,
            section_count=len(documents),
        )
        return documents

    @staticmethod
    def _extract_table_rows(
        table: Table,
        *,
        table_index: int,
        block_index: int,
    ) -> list[Document]:
        if not table.rows:
            return []

        has_header = len(table.rows) > 1
        headers = (
            [cell.text.strip() for cell in table.rows[0].cells]
            if has_header
            else []
        )
        data_rows = table.rows[1:] if has_header else table.rows
        first_row_number = 2 if has_header else 1
        documents: list[Document] = []

        for row_number, row in enumerate(
            data_rows,
            start=first_row_number,
        ):
            values = [cell.text.strip() for cell in row.cells]
            fields = []
            for index, value in enumerate(values):
                if not value:
                    continue
                column_name = (
                    headers[index]
                    if index < len(headers) and headers[index]
                    else f"Column {index + 1}"
                )
                fields.append(f"{column_name}: {value}")

            if not fields:
                continue

            documents.append(
                Document(
                    page_content="\n".join(fields),
                    metadata={
                        "source_type": "docx_table_row",
                        "extraction_method": "python-docx",
                        "table_index": table_index,
                        "row_number": row_number,
                        "column_names": headers,
                        "block_index": block_index,
                    },
                )
            )

        return documents
