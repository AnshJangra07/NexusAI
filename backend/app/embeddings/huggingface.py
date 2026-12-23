from langchain_huggingface import HuggingFaceEmbeddings

from backend.app.core.config import settings
from backend.app.core.exceptions import EmbeddingError
from backend.app.core.logging import get_logger
from backend.app.embeddings.base import BaseEmbeddingProvider

logger = get_logger(__name__)


class HuggingFaceEmbeddingProvider(BaseEmbeddingProvider):
    """Generate local text embeddings using Hugging Face models."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        self._model_name = model_name or settings.embedding_model_name
        self._device = device or settings.embedding_device

        model_kwargs: dict[str, object] = {
            "device": self._device,
        }

        if settings.hf_token is not None:
            token = settings.hf_token.get_secret_value().strip()
            if token:
                model_kwargs["token"] = token

        logger.info(
            "embedding_model_loading_started",
            provider=self.provider_name,
            model=self.model_name,
            device=self._device,
        )

        try:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self._model_name,
                model_kwargs=model_kwargs,
                encode_kwargs={
                    "batch_size": settings.embedding_batch_size,
                    "normalize_embeddings": settings.embedding_normalize,
                },
            )
        except Exception as exc:
            raise EmbeddingError(
                message="Failed to load Hugging Face embedding model.",
                details={
                    "model": self.model_name,
                    "error_type": type(exc).__name__,
                },
            ) from exc

        logger.info(
            "embedding_model_loading_completed",
            provider=self.provider_name,
            model=self.model_name,
        )

    @property
    def provider_name(self) -> str:
        return "huggingface"

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        cleaned_texts = [text.strip() for text in texts]

        if not cleaned_texts or any(not text for text in cleaned_texts):
            raise EmbeddingError(message="Document texts cannot be empty.")

        try:
            vectors = self._embeddings.embed_documents(cleaned_texts)

            if len(vectors) != len(cleaned_texts):
                raise ValueError("Embedding count does not match input count.")

            self._record_embedding_dimension(vectors)

            return vectors

        except Exception as exc:
            raise EmbeddingError(
                message="Failed to generate document embeddings.",
                details={"error_type": type(exc).__name__},
            ) from exc

    def embed_query(self, text: str) -> list[float]:
        cleaned_text = text.strip()

        if not cleaned_text:
            raise EmbeddingError(message="Query cannot be empty.")

        try:
            vector = self._embeddings.embed_query(cleaned_text)
            self._record_embedding_dimension([vector])
            return vector

        except Exception as exc:
            raise EmbeddingError(
                message="Failed to generate query embedding.",
                details={"error_type": type(exc).__name__},
            ) from exc
