# uv add qdrant-client
from hashlib import sha256
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from backend.app.core.config import settings
from backend.app.core.exceptions import VectorStoreError
from backend.app.core.logging import get_logger
from backend.app.embeddings.base import BaseEmbeddingProvider
from backend.app.embeddings.sparse import get_sparse_embedding_provider
from backend.app.vectorstores.hybrid_schema import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    collection_dimension,
    create_hybrid_collection,
    hybrid_collection_name,
    hybrid_data_name,
    publish_hybrid_collection,
)

logger = get_logger(__name__)

_shared_client: QdrantClient | None = None
_shared_client_lock = Lock()
_collection_init_lock = Lock()


def get_shared_qdrant_client() -> QdrantClient:
    global _shared_client

    with _shared_client_lock:
        if _shared_client is None:
            try:
                if settings.qdrant_url:
                    _shared_client = QdrantClient(
                        url=settings.qdrant_url,
                        api_key=settings.qdrant_api_key or None,
                    )
                else:
                    qdrant_path = Path(settings.qdrant_path)
                    qdrant_path.mkdir(
                        parents=True,
                        exist_ok=True,
                    )
                    _shared_client = QdrantClient(
                        path=str(qdrant_path),
                    )
            except Exception as exc:
                raise VectorStoreError(
                    message="Qdrant could not be initialized.",
                    details={
                        "error_type": type(exc).__name__,
                    },
                ) from exc

        return _shared_client


def close_shared_qdrant_client() -> None:
    global _shared_client

    with _shared_client_lock:
        client = _shared_client
        _shared_client = None

    if client is not None:
        client.close()


class QdrantVectorStore:
    """
    Organization-isolated Qdrant vector store.

    Isolation structure:

       Collection:
          One collection per organization, knowledge base,
          and embedding model.

       Payload:
          organization_id
          user_id
          knowledge_base_id
          document metadata
          original chunk_id
          page content

       Search:
          Ownership filters are applied inside Qdrant.

    Organization and user identifiers must come from trusted
    backend authentication data.
    """

    def __init__(
        self,
        embedding_provider: BaseEmbeddingProvider,
        *,
        organization_id: str,
        user_id: str,
        knowledge_base_id: str,
    ) -> None:
        self.embedding_provider = embedding_provider

        self.organization_id = self._validate_identifier(
            organization_id,
            field_name="organization_id",
        )

        self.user_id = self._validate_identifier(
            user_id,
            field_name="user_id",
        )

        self.knowledge_base_id = self._validate_identifier(
            knowledge_base_id,
            field_name="knowledge_base_id",
        )

        # Keep different embedding models in different collections.
        model_name = self._validate_identifier(
            embedding_provider.model_name,
            field_name="embedding_model",
        )

        namespace = f"{self.organization_id}:{self.knowledge_base_id}:{model_name}"

        self.legacy_collection_name = self._create_collection_name(namespace)
        self.hybrid_collection_name = hybrid_collection_name(self.legacy_collection_name)
        self.retrieval_mode = settings.qdrant_retrieval_mode
        self.uses_hybrid_collection = self.retrieval_mode != "legacy_dense"
        self.collection_name = (
            self.hybrid_collection_name
            if self.uses_hybrid_collection
            else self.legacy_collection_name
        )

        self._client = get_shared_qdrant_client()
        self._remote = bool(settings.qdrant_url)

        # Collection creation is delayed until the first embedding
        # is available, because its dimension must be known.
        self._collection_ready = False
        self._dimension: int | None = None

        logger.info(
            "qdrant_store_initialized",
            organization_id=self.organization_id,
            user_id=self.user_id,
            knowledge_base_id=self.knowledge_base_id,
            collection_name=self.collection_name,
            embedding_provider=embedding_provider.provider_name,
            embedding_model=model_name,
            remote=self._remote,
            retrieval_mode=self.retrieval_mode,
        )

    # ---------------------------------------------------------
    # ADD DOCUMENTS
    # ---------------------------------------------------------

    def add_documents(
        self,
        documents: list[Document],
    ) -> list[str]:
        """
        Embed and store documents in the current namespace.

        Returns deterministic Qdrant point IDs.
        """

        if not documents:
            raise VectorStoreError(message="No documents were provided for vector storage.")

        prepared_documents: list[Document] = []
        vector_ids: list[str] = []
        texts: list[str] = []

        for position, document in enumerate(documents, start=1):
            if not isinstance(document, Document):
                raise VectorStoreError(
                    message="An invalid document object was provided.",
                    details={"position": position},
                )

            text = document.page_content.strip()

            if not text:
                raise VectorStoreError(
                    message="An empty document cannot be stored.",
                    details={"position": position},
                )

            chunk_id = document.metadata.get("chunk_id")

            if not chunk_id or not str(chunk_id).strip():
                raise VectorStoreError(
                    message="A document is missing its chunk_id.",
                    details={"position": position},
                )

            metadata = dict(document.metadata)

            self._validate_existing_ownership(
                metadata=metadata,
                position=position,
            )

            # Always enforce trusted namespace values.
            metadata.update(
                {
                    "organization_id": self.organization_id,
                    "user_id": self.user_id,
                    "knowledge_base_id": self.knowledge_base_id,
                }
            )

            sanitized_metadata = self._sanitize_metadata(metadata)

            prepared_documents.append(
                Document(
                    page_content=text,
                    metadata=sanitized_metadata,
                )
            )

            texts.append(text)

            vector_ids.append(self._create_vector_id(str(chunk_id)))

        try:
            self._check_active_index()
            # BaseEmbeddingProvider must implement the LangChain
            # embedding interface: embed_documents() and embed_query().
            embeddings = self.embedding_provider.embed_documents(texts)

            if len(embeddings) != len(prepared_documents):
                raise ValueError("Embedding count does not match document count.")

            if not embeddings:
                raise ValueError("The embedding provider returned no vectors.")

            dimension = len(embeddings[0])

            self._validate_vectors(
                embeddings,
                expected_count=len(prepared_documents),
                expected_dimension=dimension,
            )

            self._ensure_collection(dimension)

            sparse_vectors = (
                get_sparse_embedding_provider().embed_documents(texts)
                if self.uses_hybrid_collection
                else [None] * len(texts)
            )
            points = []

            for document, vector, vector_id, sparse in zip(
                prepared_documents,
                embeddings,
                vector_ids,
                sparse_vectors,
                strict=True,
            ):
                payload = {
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                }

                point_vector = vector
                if self.uses_hybrid_collection:
                    point_vector = {DENSE_VECTOR: vector}
                    # Stopword-only chunks can have no lexical terms.
                    if sparse is not None and sparse.indices:
                        point_vector[SPARSE_VECTOR] = sparse

                points.append(
                    models.PointStruct(
                        id=vector_id,
                        vector=point_vector,
                        payload=payload,
                    )
                )

            self._client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

        except Exception as exc:
            if isinstance(exc, VectorStoreError):
                raise

            raise VectorStoreError(
                message="Documents could not be stored in Qdrant.",
                details={
                    "document_count": len(prepared_documents),
                    "error_type": type(exc).__name__,
                },
            ) from exc

        logger.info(
            "qdrant_documents_storage_completed",
            organization_id=self.organization_id,
            user_id=self.user_id,
            knowledge_base_id=self.knowledge_base_id,
            document_count=len(prepared_documents),
        )

        return vector_ids

    def similarity_search(
        self,
        query: str,
        *,
        k: int | None = None,
        document_id: str | None = None,
    ) -> list[Document]:
        """
        Search only within the authenticated user's namespace.
        """

        cleaned_query = query.strip()

        if not cleaned_query:
            raise VectorStoreError(message="The similarity-search query cannot be empty.")

        result_limit = settings.retrieval_top_k if k is None else k

        if (
            isinstance(result_limit, bool)
            or not isinstance(result_limit, int)
            or result_limit < 1
            or result_limit > 50
        ):
            raise VectorStoreError(message="The retrieval limit must be between 1 and 50.")

        if document_id is not None:
            document_id = self._validate_identifier(
                document_id,
                field_name="document_id",
            )

        try:
            self._check_active_index()
            embedding_start = perf_counter()
            query_vector = self.embedding_provider.embed_query(cleaned_query)
            embedding_ms = (perf_counter() - embedding_start) * 1000

            self._validate_vectors(
                [query_vector],
                expected_count=1,
                expected_dimension=len(query_vector),
            )

            self._ensure_collection(len(query_vector))

            search_filter = self._build_search_filter(document_id)
            search_start = perf_counter()
            response = self._search(
                query=cleaned_query,
                query_vector=query_vector,
                search_filter=search_filter,
                result_limit=result_limit,
            )

            search_ms = (perf_counter() - search_start) * 1000

            results: list[Document] = []

            for point in response.points:
                payload = point.payload or {}

                page_content = payload.get("page_content", "")
                metadata = payload.get("metadata", {})

                if not isinstance(page_content, str):
                    continue

                if not isinstance(metadata, dict):
                    metadata = {}

                results.append(
                    Document(
                        page_content=page_content,
                        metadata=metadata,
                    )
                )

        except Exception as exc:
            if isinstance(exc, VectorStoreError):
                raise

            raise VectorStoreError(
                message="Qdrant similarity search failed.",
                details={
                    "organization_id": self.organization_id,
                    "user_id": self.user_id,
                    "knowledge_base_id": self.knowledge_base_id,
                    "error_type": type(exc).__name__,
                },
            ) from exc

        logger.info(
            "qdrant_similarity_search_completed",
            organization_id=self.organization_id,
            user_id=self.user_id,
            knowledge_base_id=self.knowledge_base_id,
            result_count=len(results),
            requested_results=result_limit,
            retrieval_mode=self.retrieval_mode,
            embedding_ms=round(embedding_ms, 2),
            search_ms=round(search_ms, 2),
        )

        return results

    def _build_search_filter(self, document_id: str | None = None) -> models.Filter:
        # Authorization filters are applied before ranking.
        filter_conditions = [
            models.FieldCondition(
                key="metadata.organization_id",
                match=models.MatchValue(value=self.organization_id),
            ),
            models.FieldCondition(
                key="metadata.user_id",
                match=models.MatchValue(value=self.user_id),
            ),
            models.FieldCondition(
                key="metadata.knowledge_base_id",
                match=models.MatchValue(value=self.knowledge_base_id),
            ),
        ]

        if document_id is not None:
            filter_conditions.append(
                models.FieldCondition(
                    key="metadata.document_id",
                    match=models.MatchValue(value=document_id),
                )
            )

        return models.Filter(must=filter_conditions)

    def _search(
        self,
        *,
        query: str,
        query_vector: list[float],
        search_filter: models.Filter,
        result_limit: int,
    ):
        common = {
            "collection_name": self.collection_name,
            "query_filter": search_filter,
            "limit": result_limit,
            "with_payload": True,
        }

        dense_params = (
            models.SearchParams(
                hnsw_ef=settings.qdrant_hnsw_ef, exact=settings.qdrant_exact_search,
            )
            if self._remote else None
        )

        if self.retrieval_mode == "hybrid":
            sparse = get_sparse_embedding_provider().embed_query(query)
            if sparse.indices:
                depth = max(result_limit, settings.qdrant_hybrid_prefetch_k)
                return self._client.query_points(
                    **common,
                    prefetch=[
                        models.Prefetch(
                            query=query_vector,
                            using=DENSE_VECTOR,
                            params=dense_params,
                            filter=search_filter,
                            limit=depth,
                        ),
                        models.Prefetch(
                            query=sparse,
                            using=SPARSE_VECTOR,
                            filter=search_filter,
                            limit=depth,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                )

        # Also handles queries containing no BM25 lexical terms.
        if self.uses_hybrid_collection:
            return self._client.query_points(
                **common, query=query_vector, using=DENSE_VECTOR, search_params=dense_params,
            )
        return self._client.query_points(**common, query=query_vector, search_params=dense_params)

    def _check_active_index(self) -> None:
        # Once migrated, never inadvertently serve or mutate the stale legacy snapshot.
        if (
            not self.uses_hybrid_collection
            and self._client.collection_exists(self.hybrid_collection_name)
        ):
            raise VectorStoreError(
                message="This knowledge base has migrated. Select hybrid or hybrid_dense mode."
            )

    def delete_chunks(
        self,
        chunk_ids: list[str],
    ) -> None:
        """
        Delete chunks using their original chunk IDs.

        Original chunk IDs are converted into the same deterministic
        UUIDs used during insertion.
        """

        cleaned_ids = [
            chunk_id.strip()
            for chunk_id in chunk_ids
            if isinstance(chunk_id, str) and chunk_id.strip()
        ]

        if not cleaned_ids:
            raise VectorStoreError(message="No chunk IDs were provided for deletion.")

        vector_ids = [self._create_vector_id(chunk_id) for chunk_id in cleaned_ids]

        try:
            self._check_active_index()
            if self.uses_hybrid_collection and not self._client.collection_exists(
                self.collection_name
            ):
                raise VectorStoreError(message="Hybrid collection is not ready.")
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=vector_ids),
                wait=True,
            )

        except Exception as exc:
            if isinstance(exc, VectorStoreError):
                raise
            raise VectorStoreError(
                message="Chunks could not be deleted from Qdrant.",
                details={
                    "chunk_count": len(cleaned_ids),
                    "error_type": type(exc).__name__,
                },
            ) from exc

        logger.info(
            "qdrant_chunks_deleted",
            organization_id=self.organization_id,
            user_id=self.user_id,
            knowledge_base_id=self.knowledge_base_id,
            chunk_count=len(cleaned_ids),
        )

    def _ensure_collection(
        self,
        dimension: int,
    ) -> None:
        """
        Create the collection if it does not exist.

        Existing collections must use the same embedding dimension.
        """

        if dimension < 1:
            raise VectorStoreError(message="Embedding dimension must be positive.")

        self._check_active_index()
        if self._collection_ready:
            if dimension != self._dimension:
                raise VectorStoreError(message="Embedding dimension does not match the collection.")
            return

        try:
            # Protect initial collection creation inside this process.
            with _collection_init_lock:
                if not self._client.collection_exists(self.collection_name):
                    if self.uses_hybrid_collection:
                        # Existing data must be explicitly migrated; never silently start empty.
                        data_name = hybrid_data_name(self.legacy_collection_name)
                        if (
                            self._client.collection_exists(self.legacy_collection_name)
                            or self._client.collection_exists(data_name)
                        ):
                            raise VectorStoreError(
                                message="Hybrid index is not published. Complete offline migration."
                            )
                        create_hybrid_collection(
                            self._client, data_name, dimension, server=self._remote,
                        )
                        publish_hybrid_collection(self._client, self.legacy_collection_name)
                    else:
                        self._client.create_collection(
                            collection_name=self.collection_name,
                            vectors_config=models.VectorParams(
                                size=dimension,
                                distance=models.Distance.COSINE,
                            ),
                        )

                existing_dimension = collection_dimension(
                    self._client, self.collection_name, hybrid=self.uses_hybrid_collection
                )
                if existing_dimension != dimension:
                    raise VectorStoreError(
                        message="Qdrant collection has a different embedding dimension.",
                        details={
                            "collection_dimension": existing_dimension,
                            "requested_dimension": dimension,
                            "collection_name": self.collection_name,
                        },
                    )
                self._dimension = dimension
                self._collection_ready = True

        except Exception as exc:
            if isinstance(exc, VectorStoreError):
                raise

            raise VectorStoreError(
                message="Qdrant collection could not be created or verified.",
                details={
                    "collection_name": self.collection_name,
                    "dimension": dimension,
                    "error_type": type(exc).__name__,
                },
            ) from exc

    def _validate_existing_ownership(
        self,
        *,
        metadata: dict[str, Any],
        position: int,
    ) -> None:
        expected_values = {
            "organization_id": self.organization_id,
            "user_id": self.user_id,
            "knowledge_base_id": self.knowledge_base_id,
        }

        for field_name, expected_value in expected_values.items():
            existing_value = metadata.get(field_name)

            if existing_value is not None and str(existing_value) != expected_value:
                raise VectorStoreError(
                    message=(
                        "Document ownership metadata does not match "
                        "the active vector-store namespace."
                    ),
                    details={
                        "position": position,
                        "field": field_name,
                    },
                )

    @staticmethod
    def _validate_identifier(
        value: str,
        *,
        field_name: str,
    ) -> str:
        if not isinstance(value, str):
            raise VectorStoreError(message=f"{field_name} must be a string.")

        cleaned_value = value.strip()

        if not cleaned_value:
            raise VectorStoreError(message=f"{field_name} cannot be empty.")

        return cleaned_value

    @staticmethod
    def _create_collection_name(value: str) -> str:
        """
        Create a stable, Qdrant-safe collection name.

        The original identifiers are not exposed in the collection name.
        """

        digest = sha256(value.encode("utf-8")).hexdigest()[:32]

        return f"nexus_{digest}"

    def _create_vector_id(self, chunk_id: str) -> str:
        """
        Convert a chunk ID into a deterministic UUID.

        The same chunk in the same namespace always produces
        the same Qdrant point ID.
        """

        value = f"{self.organization_id}:{self.user_id}:{self.knowledge_base_id}:{chunk_id}"

        return str(uuid5(NAMESPACE_URL, value))

    @staticmethod
    def _sanitize_metadata(
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Keep JSON-compatible metadata.

        Unlike the current Chroma sanitizer, this preserves
        nested dictionaries and lists, which are useful for ACL data.
        """

        def is_json_compatible(value: Any) -> bool:
            if value is None or isinstance(
                value,
                (str, bool, int),
            ):
                return True

            if isinstance(value, float):
                return isfinite(value)

            if isinstance(value, list):
                return all(is_json_compatible(item) for item in value)

            if isinstance(value, dict):
                return all(
                    isinstance(key, str) and is_json_compatible(item) for key, item in value.items()
                )

            return False

        return {
            str(key): value
            for key, value in metadata.items()
            if isinstance(key, str) and is_json_compatible(value)
        }

    @staticmethod
    def _validate_vectors(
        vectors: list[list[float]],
        *,
        expected_count: int,
        expected_dimension: int,
    ) -> None:
        if len(vectors) != expected_count:
            raise VectorStoreError(
                message="The embedding provider returned an unexpected number of vectors."
            )

        if expected_dimension < 1:
            raise VectorStoreError(message="The embedding provider returned an empty vector.")

        for position, vector in enumerate(vectors, start=1):
            if len(vector) != expected_dimension:
                raise VectorStoreError(
                    message="Embedding vectors have inconsistent dimensions.",
                    details={"position": position},
                )

            if not all(isfinite(float(value)) for value in vector):
                raise VectorStoreError(
                    message="An embedding vector contains invalid numeric values.",
                    details={"position": position},
                )
