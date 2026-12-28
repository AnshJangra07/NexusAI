"""CPU-based BM25 embeddings shared by indexing, migration and retrieval."""
from math import isfinite
from threading import Lock
from typing import TYPE_CHECKING

from qdrant_client import models

from backend.app.core.exceptions import EmbeddingError

if TYPE_CHECKING:
    from fastembed import SparseTextEmbedding

BM25_MODEL = "Qdrant/bm25"


class BM25EmbeddingProvider:
    def __init__(self) -> None:
        self._model: SparseTextEmbedding | None = None
        self._lock = Lock()

    def _load_model(self) -> "SparseTextEmbedding":
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=BM25_MODEL)
        return self._model

    @staticmethod
    def _convert(embedding) -> models.SparseVector:
        indices = [int(index) for index in embedding.indices]
        values = [float(value) for value in embedding.values]
        if (
            len(indices) != len(values)
            or len(set(indices)) != len(indices)
            or any(index < 0 or index >= 2**32 for index in indices)
            or not all(isfinite(value) for value in values)
        ):
            raise EmbeddingError(message="Invalid BM25 sparse embedding.")
        return models.SparseVector(indices=indices, values=values)

    def embed_documents(self, texts: list[str]) -> list[models.SparseVector]:
        if not texts:
            return []
        with self._lock:
            result = [
                self._convert(vector)
                for vector in self._load_model().embed(texts)
            ]
        if len(result) != len(texts):
            raise EmbeddingError(message="Unexpected BM25 embedding count.")
        return result

    def embed_query(self, query: str) -> models.SparseVector:
        with self._lock:
            result = [
                self._convert(vector)
                for vector in self._load_model().query_embed(query)
            ]
        if len(result) != 1:
            raise EmbeddingError(message="Unexpected BM25 query embedding count.")
        return result[0]


# One lazy CPU model per process, without loading it on legacy dense paths.
_bm25_provider = BM25EmbeddingProvider()


def get_sparse_embedding_provider() -> BM25EmbeddingProvider:
    return _bm25_provider
