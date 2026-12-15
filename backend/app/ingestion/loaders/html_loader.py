from pathlib import Path

from bs4 import BeautifulSoup, Tag
from langchain_core.documents import Document

from backend.app.core.exceptions import (
    AppError,
    DocumentParsingError,
)
from backend.app.core.logging import get_logger
from backend.app.ingestion.loaders.base import BaseDocumentLoader


logger = get_logger(__name__)


class HTMLDocumentLoader(BaseDocumentLoader):
    """Extract readable blocks and table rows from local HTML files."""

    supported_extensions = {".html", ".htm"}

    def load(self, source: Path) -> list[Document]:
        source = self.validate_source(source, self.supported_extensions)
        logger.info("html_loading_started", filename=source.name)

        try:
            soup = BeautifulSoup(source.read_bytes(), "html.parser")
            title = soup.title.get_text(" ", strip=True) if soup.title else ""
            for element in soup.find_all(
                [
                    "script",
                    "style",
                    "noscript",
                    "template",
                    "svg",
                    "nav",
                    "footer",
                    "form",
                ]
            ):
                element.decompose()

            body = soup.body or soup
            documents: list[Document] = []
            tables = [
                table
                for table in body.find_all("table")
                if table.find_parent("table") is None
            ]
            for table_index, table in enumerate(tables, start=1):
                documents.extend(
                    self._extract_table_rows(
                        table,
                        table_index=table_index,
                        page_title=title,
                    )
                )
                table.decompose()

            text = body.get_text("\n", strip=True)
            if text:
                documents.insert(
                    0,
                    Document(
                        page_content=text,
                        metadata={
                            "source_type": "html_page",
                            "extraction_method": "beautifulsoup",
                            "page_title": title,
                        },
                    ),
                )
        except AppError:
            raise
        except Exception as exc:
            raise DocumentParsingError(
                message="The HTML document could not be parsed.",
                details={
                    "path": str(source),
                    "error_type": type(exc).__name__,
                },
            ) from exc

        if not documents:
            raise DocumentParsingError(
                message="No readable content was found in the HTML file.",
                details={"path": str(source)},
            )

        self.add_source_metadata(documents, source, "html")
        logger.info(
            "html_loading_completed",
            filename=source.name,
            content_block_count=len(documents),
        )
        return documents

    @staticmethod
    def _extract_table_rows(
        table: Tag,
        *,
        table_index: int,
        page_title: str,
    ) -> list[Document]:
        rows = [
            row
            for row in table.find_all("tr")
            if row.find_parent("table") is table
        ]
        if not rows:
            return []

        header_cells = rows[0].find_all(["th", "td"], recursive=False)
        has_header = len(rows) > 1
        column_names = (
            [cell.get_text(" ", strip=True) for cell in header_cells]
            if has_header
            else []
        )
        data_rows = rows[1:] if has_header else rows
        first_row_number = 2 if has_header else 1
        documents: list[Document] = []

        for row_number, row in enumerate(
            data_rows,
            start=first_row_number,
        ):
            cells = row.find_all(["th", "td"], recursive=False)
            fields = []
            for index, cell in enumerate(cells):
                value = cell.get_text(" ", strip=True)
                if not value:
                    continue
                column_name = (
                    column_names[index]
                    if index < len(column_names) and column_names[index]
                    else f"Column {index + 1}"
                )
                fields.append(f"{column_name}: {value}")

            if not fields:
                continue

            documents.append(
                Document(
                    page_content="\n".join(fields),
                    metadata={
                        "source_type": "html_table_row",
                        "extraction_method": "beautifulsoup",
                        "table_index": table_index,
                        "row_number": row_number,
                        "column_names": column_names,
                        "page_title": page_title,
                    },
                )
            )

        return documents
