import math
import time

import tiktoken
from langchain_openai import OpenAIEmbeddings

from backend.app.core.config import settings
from backend.app.core.exceptions import EmbeddingError
from backend.app.core.logging import get_logger
from backend.app.embeddings.base import BaseEmbeddingProvider


logger = get_logger(__name__)


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
   """Create embeddings through the OpenAI API."""

   def __init__(self, model_name: str | None = None) -> None:
      api_key = settings.openai_api_key
      if api_key is None or not api_key.get_secret_value().strip():
         raise EmbeddingError(
               message="OPENAI_API_KEY is not configured."
         )

      self._model_name = (
         model_name or settings.openai_embedding_model
      )

      try:
         self._encoding = tiktoken.encoding_for_model(
               self._model_name
         )
      except KeyError:
         self._encoding = tiktoken.get_encoding("cl100k_base")

      try:
         self._embeddings = OpenAIEmbeddings(
               model=self._model_name,
               api_key=api_key.get_secret_value(),
               dimensions=settings.openai_embedding_dimensions,
               chunk_size=settings.openai_embedding_batch_size,
               embedding_ctx_length=settings.openai_embedding_max_input_tokens,
               timeout=settings.openai_timeout_seconds,
               max_retries=settings.openai_embedding_max_retries,
               retry_min_seconds=math.ceil(
                  settings.openai_embedding_initial_retry_delay
               ),
               retry_max_seconds=math.ceil(
                  settings.openai_embedding_max_retry_delay
               ),
         )
      except Exception as exc:
         raise EmbeddingError(
               message="Failed to initialize OpenAI embeddings.",
               details={"error_type": type(exc).__name__},
         ) from exc

   @property
   def provider_name(self) -> str:
      return "openai"

   @property
   def model_name(self) -> str:
      return self._model_name

   def embed_documents(
      self,
      texts: list[str],
   ) -> list[list[float]]:
      cleaned_texts = [text.strip() for text in texts]

      if not cleaned_texts or any(not text for text in cleaned_texts):
         raise EmbeddingError(
               message="Document texts cannot be empty."
         )

      batches = self._create_batches(cleaned_texts)
      vectors: list[list[float]] = []

      logger.info(
         "openai_document_embedding_started",
         document_count=len(cleaned_texts),
         batch_count=len(batches),
         model=self.model_name,
      )

      for batch_number, batch in enumerate(batches, start=1):
         try:
               batch_vectors = self._embeddings.embed_documents(batch)
         except Exception as exc:
               raise EmbeddingError(
                  message="Failed to generate document embeddings.",
                  details={
                     "operation": "embed_documents",
                     "batch_number": batch_number,
                     "error_type": type(exc).__name__,
                  },
               ) from exc

         if len(batch_vectors) != len(batch):
               raise EmbeddingError(
                  message=(
                     "The number of returned vectors does not match "
                     "the number of document texts."
                  ),
                  details={
                     "batch_number": batch_number,
                     "text_count": len(batch),
                     "vector_count": len(batch_vectors),
                  },
               )

         vectors.extend(batch_vectors)

         if (
               batch_number < len(batches)
               and settings.openai_embedding_batch_delay > 0
         ):
               time.sleep(settings.openai_embedding_batch_delay)

      logger.info(
         "openai_document_embedding_completed",
         document_count=len(cleaned_texts),
         batch_count=len(batches),
         vector_dimension=len(vectors[0]),
      )
      self._record_embedding_dimension(vectors)
      return vectors

   def embed_query(self, text: str) -> list[float]:
      cleaned_text = text.strip()

      if not cleaned_text:
         raise EmbeddingError(
               message="Query cannot be empty."
         )

      token_count = self._count_tokens(cleaned_text)
      if token_count > settings.openai_embedding_max_input_tokens:
         raise EmbeddingError(
               message="The query exceeds the configured token limit.",
               details={
                  "token_count": token_count,
                  "maximum_tokens": (
                     settings.openai_embedding_max_input_tokens
                  ),
               },
         )

      try:
         vector = self._embeddings.embed_query(cleaned_text)
      except Exception as exc:
         raise EmbeddingError(
               message="Failed to generate query embedding.",
               details={
                  "operation": "embed_query",
                  "error_type": type(exc).__name__,
               },
         ) from exc

      logger.info(
         "openai_query_embedding_completed",
         vector_dimension=len(vector),
         model=self.model_name,
      )
      self._record_embedding_dimension([vector])
      return vector

   def _create_batches(
      self,
      texts: list[str],
   ) -> list[list[str]]:
      batches: list[list[str]] = []
      current_batch: list[str] = []
      current_token_count = 0

      for position, text in enumerate(texts, start=1):
         token_count = self._count_tokens(text)

         if token_count > settings.openai_embedding_max_input_tokens:
               raise EmbeddingError(
                  message=(
                     "A document exceeds the configured input-token limit."
                  ),
                  details={
                     "position": position,
                     "token_count": token_count,
                     "maximum_tokens": (
                           settings.openai_embedding_max_input_tokens
                     ),
                  },
               )

         if token_count > settings.openai_embedding_max_batch_tokens:
               raise EmbeddingError(
                  message=(
                     "A document exceeds the configured batch-token limit."
                  ),
                  details={
                     "position": position,
                     "token_count": token_count,
                     "maximum_tokens": (
                           settings.openai_embedding_max_batch_tokens
                     ),
                  },
               )

         exceeds_item_limit = (
               len(current_batch) >= settings.openai_embedding_batch_size
         )
         exceeds_token_limit = (
               bool(current_batch)
               and current_token_count + token_count
               > settings.openai_embedding_max_batch_tokens
         )

         if exceeds_item_limit or exceeds_token_limit:
               batches.append(current_batch)
               current_batch = []
               current_token_count = 0

         current_batch.append(text)
         current_token_count += token_count

      if current_batch:
         batches.append(current_batch)

      return batches

   def _count_tokens(self, text: str) -> int:
      return len(
         self._encoding.encode(
               text,
               disallowed_special=(),
         )
      )
