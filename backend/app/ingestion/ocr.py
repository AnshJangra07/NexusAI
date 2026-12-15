from PIL import Image
import pytesseract
from pytesseract.pytesseract import TesseractNotFoundError

from backend.app.core.config import settings
from backend.app.core.exceptions import DocumentParsingError


def extract_text_from_image(image: Image.Image, *, source: str) -> str:
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    try:
        return pytesseract.image_to_string(
            image,
            lang=settings.ocr_language,
            timeout=settings.ocr_timeout_seconds,
        ).strip()
    except TesseractNotFoundError as exc:
        raise DocumentParsingError(
            message=(
                "Tesseract OCR was not found. Install Tesseract or set "
                "TESSERACT_CMD to its executable path."
            ),
            details={"source": source},
        ) from exc
    except Exception as exc:
        raise DocumentParsingError(
            message="Tesseract could not extract text from the image.",
            details={
                "source": source,
                "error_type": type(exc).__name__,
            },
        ) from exc
