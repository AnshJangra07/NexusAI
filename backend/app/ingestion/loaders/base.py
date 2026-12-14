# installations
# uv add langchain-core

from abc import ABC, abstractmethod
from hashlib import sha256
from pathlib import Path

from langchain_core.documents import Document

from backend.app.core.exceptions import (
    DocumentNotFoundError,
    UnsupportedDocumentTypeError,
)


class BaseDocumentLoader(ABC):
    """Common interface and metadata helpers for document loaders."""

    @abstractmethod
    def load(self, source: Path) -> list[Document]:
        """Load a source and return LangChain Document objects."""
        raise NotImplementedError

    @staticmethod
    def validate_source(
        source: Path,
        supported_extensions: set[str],
    ) -> Path:
        source = source.expanduser().resolve()

        if not source.exists() or not source.is_file():
            raise DocumentNotFoundError(details={"path": str(source)})

        if source.suffix.lower() not in supported_extensions:
            raise UnsupportedDocumentTypeError(
                details={
                    "path": str(source),
                    "extension": source.suffix,
                }
            )

        return source

    @staticmethod
    def add_source_metadata(
        documents: list[Document],
        source: Path,
        file_type: str,
    ) -> None:
        file_hash = BaseDocumentLoader._calculate_sha256(source)
        total_documents = len(documents)
        file_size = source.stat().st_size

        for index, document in enumerate(documents, start=1):
            source_row = document.metadata.get("row")
            page_number = (
                source_row + 1
                if isinstance(source_row, int)
                else index
            )
            document.metadata.update(
                {
                    "document_id": file_hash,
                    "page_id": f"{file_hash}:{page_number}",
                    "source": str(source),
                    "filename": source.name,
                    "file_type": file_type,
                    "file_hash": file_hash,
                    "file_size_bytes": file_size,
                    "page_number": page_number,
                    "total_pages": total_documents,
                }
            )

    @staticmethod
    def _calculate_sha256(source: Path) -> str:
        digest = sha256()
        with source.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()