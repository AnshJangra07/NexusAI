from pathlib import Path

from PIL import Image
from langchain_core.documents import Document

from backend.app.core.exceptions import (
    AppError,
    DocumentParsingError,
)
from backend.app.core.logging import get_logger
from backend.app.ingestion.loaders.base import BaseDocumentLoader
from backend.app.ingestion.ocr import extract_text_from_image


logger = get_logger(__name__)


class ImageDocumentLoader(BaseDocumentLoader):
    """Extract text from PNG and JPEG images using Tesseract OCR."""

    supported_extensions = {".png", ".jpg", ".jpeg"}

    def load(self, source: Path) -> list[Document]:
        source = self.validate_source(source, self.supported_extensions)
        logger.info("image_ocr_started", filename=source.name)

        try:
            with Image.open(source) as image:
                width, height = image.size
                rgb_image = image.convert("RGB")
                try:
                    text = extract_text_from_image(
                        rgb_image,
                        source=str(source),
                    )
                finally:
                    rgb_image.close()
        except AppError:
            raise
        except Exception as exc:
            raise DocumentParsingError(
                message="The image file could not be opened.",
                details={
                    "path": str(source),
                    "error_type": type(exc).__name__,
                },
            ) from exc

        if not text:
            raise DocumentParsingError(
                message="No text could be extracted from the image.",
                details={"path": str(source)},
            )

        document = Document(
            page_content=text,
            metadata={
                "source_type": "image",
                "extraction_method": "tesseract_ocr",
                "ocr_used": True,
                "image_width": width,
                "image_height": height,
            },
        )
        documents = [document]
        self.add_source_metadata(
            documents,
            source,
            source.suffix.lower().lstrip("."),
        )
        logger.info(
            "image_ocr_completed",
            filename=source.name,
            content_length=len(text),
        )
        return documents
