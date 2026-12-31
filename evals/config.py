import atexit

from evals.corpus import active_corpus

from backend.app.core.config import settings
from backend.app.embeddings.factory import get_embedding_provider
from backend.app.retrieval.factory import get_retrieval_service
from backend.app.vectorstores.hybrid_schema import (
   collection_dimension,
   hybrid_collection_name,
)
from backend.app.vectorstores.qdrant_store import (
   QdrantVectorStore,
   close_shared_qdrant_client,
)

# Verification from the existing Qdrant Collection
EXPECTED_COLLECTION = "nexus_1205cf58328c1fda17a1f4a8594ad202"
EXPECTED_POINT_COUNT = 9535

ORGANIZATION_ID = "eval-org"
USER_ID = "eval-user"
KNOWLEDGE_BASE_ID = "erb-1132-42-BAAI-bge-m3-1500-200"

EXPECTED_EMBEDDING_MODEL = "BAAI/bge-m3"

_CORPUS = active_corpus()
if _CORPUS is not None:
   EXPECTED_COLLECTION = _CORPUS["collection"]
   EXPECTED_POINT_COUNT = _CORPUS["point_count"]
   KNOWLEDGE_BASE_ID = _CORPUS["knowledge_base_id"]


def build_read_only_retrieval_service():
   """
   Build the existing retrieval pipeline after verifying
   the exact Qdrant collection.

   This function never creates, updates, or deletes points.
   """
   if settings.embedding_provider != "huggingface":
      raise RuntimeError(
         "Expected Hugging Face embedding provider."
      )

   if _CORPUS is not None and settings.qdrant_retrieval_mode != "hybrid":
      raise RuntimeError("Multisource evaluation requires QDRANT_RETRIEVAL_MODE=hybrid.")

   embedding_provider = get_embedding_provider()

   if embedding_provider.model_name != EXPECTED_EMBEDDING_MODEL:
      raise RuntimeError(
         f"Wrong embedding model: {embedding_provider.model_name}"
      )

   store = QdrantVectorStore(
      embedding_provider=embedding_provider,
      organization_id = ORGANIZATION_ID,
      user_id = USER_ID,
      knowledge_base_id = KNOWLEDGE_BASE_ID
   )
   atexit.register(close_shared_qdrant_client)

   # Verify the selected production index before any retrieval.
   expected_collection = (
      hybrid_collection_name(EXPECTED_COLLECTION)
      if store.uses_hybrid_collection
      else EXPECTED_COLLECTION
   )
   if store.collection_name != expected_collection:
      raise RuntimeError(
         "Collection name mismatch. Evaluation stopped"
      )

   client = store._client

   if not client.collection_exists(expected_collection):
      raise RuntimeError(
         "Expected Qdrant collection does not exist."
         "Evaluation stopeed to prevent collection creation"
      )

   point_count = client.count(
      collection_name=expected_collection,
      exact = True
   ).count

   if point_count != EXPECTED_POINT_COUNT:
      raise RuntimeError(
         f"Expected {EXPECTED_POINT_COUNT} points; found {point_count}."
      )

   points, _ = client.scroll(
      collection_name=expected_collection,
      limit=1,
      with_payload=True,
      with_vectors=False
   )

   if not points:
      raise RuntimeError("The verified collection is empty.")

   metadata = (points[0].payload or {}).get("metadata", {})

   expected_namespace = {
      "organization_id": ORGANIZATION_ID,
      "user_id": USER_ID,
      "knowledge_base_id":KNOWLEDGE_BASE_ID
   }

   for key, expected_value in expected_namespace.items():
      if metadata.get(key) != expected_value:
         raise RuntimeError(
            f"Namespace mismatch for {key}. Evaluation stopped."
         )

   # Prevent collection creation during retrieval.
   store._dimension = collection_dimension(
      client,
      expected_collection,
      hybrid=store.uses_hybrid_collection,
   )
   if _CORPUS is not None and store._dimension != _CORPUS["dimension"]:
      raise RuntimeError("Multisource collection dimension mismatch.")
   store._collection_ready = True

   retrieval_service = get_retrieval_service(vector_store=store)

   print("Qdrant evaluation connection verified.")
   print(f"Collection: {store.collection_name}")
   print(f"Retrieval mode: {store.retrieval_mode}")
   print(f"Existing points: {point_count}")
   print(f"Embedding model: {embedding_provider.model_name}")
   print(f"Vector dimension: {store._dimension}")

   return retrieval_service