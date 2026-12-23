from abc import abstractmethod
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings

from backend.app.core.exceptions import EmbeddingError


class BaseEmbeddingProvider(Embeddings):
   """Common interface for all embedding-model providers."""

   @property
   def embedding_dimension(self) -> int | None:
      return getattr(self, "_embedding_dimension", None)

   def _record_embedding_dimension(
      self,
      vectors: Sequence[Sequence[float]],
   ) -> None:
      if not vectors:
         raise EmbeddingError(
               message="The embedding provider returned no vectors."
         )

      dimension = len(vectors[0])

      if dimension < 1 or any(
         len(vector) != dimension
         for vector in vectors
      ):
         raise EmbeddingError(
               message="The embedding provider returned inconsistent vector dimensions."
         )

      if (
         self.embedding_dimension is not None
         and self.embedding_dimension != dimension
      ):
         raise EmbeddingError(
               message="The embedding provider returned an unexpected vector dimension.",
               details={
                  "previous_dimension": self.embedding_dimension,
                  "received_dimension": dimension,
               },
         )

      self._embedding_dimension = dimension

   @property
   @abstractmethod
   def provider_name(self) -> str:
      """Return the embedding provider name."""
      raise NotImplementedError

   @property
   @abstractmethod
   def model_name(self) -> str:
      """Return the embedding model name."""
      raise NotImplementedError

   @abstractmethod
   def embed_documents(
      self,
      texts: list[str],
   ) -> list[list[float]]:
      """Convert multiple document texts into vectors."""
      raise NotImplementedError

   @abstractmethod
   def embed_query(
      self,
      text: str,
   ) -> list[float]:
      """Convert one user query into a vector."""
      raise NotImplementedError
   
# uv run python -c "from backend.app.embeddings.base import BaseEmbeddingProvider; print('BaseEmbeddingProvider imported successfully')"