import atexit

from backend.app.core.config import settings
from backend.app.embeddings.factory import get_embedding_provider
from backend.app.retrieval.service import RetrievalService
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

   # Verify the exaact collection before any retrieval
   if store.collection_name != EXPECTED_COLLECTION:
      raise RuntimeError(
         "Collection name mismatch. Evaluation stopped"
      )

   client = store._client

   if not client.collection_exists(EXPECTED_COLLECTION):
      raise RuntimeError(
         "Expected Qdrant collection does not exist."
         "Evaluation stopeed to prevent collection creation"
      )

   collection_info = client.get_collection(EXPECTED_COLLECTION)

   point_count = client.count(
      collection_name=EXPECTED_COLLECTION,
      exact = True
   ).count

   points, _ = client.scroll(
      collection_name=EXPECTED_COLLECTION,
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
   vector_config = collection_info.config.params.vectors

   if not hasattr(vector_config, "size") or vector_config.size is None:
      raise RuntimeError(
         "Unexpected Qdrant vector configuration."
      )

   store._dimension = vector_config.size
   store._collection_ready = True

   retrieval_service = RetrievalService(
      vector_store=store,
      default_k=5,
      max_k=20
   )

   print("Qdrant evaluation connection verified.")
   print(f"Collection: {store.collection_name}")
   print(f"Existing points: {point_count}")
   print(f"Embedding model: {embedding_provider.model_name}")
   print(f"Vector dimension: {store._dimension}")

   return retrieval_service