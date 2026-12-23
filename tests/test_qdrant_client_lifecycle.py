import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from backend.app.core.config import settings
from backend.app.vectorstores import (
    qdrant_store,
)
from backend.app.vectorstores.qdrant_store import (
    QdrantVectorStore,
)


class QdrantClientLifecycleTests(unittest.TestCase):
    def test_qdrant_client_is_shared_for_local_storage(self) -> None:
       with TemporaryDirectory() as temporary_directory:
          with (
             patch.object(
                qdrant_store,
                "_shared_client",
                None,
             ),
             patch.object(settings, "qdrant_url", None),
             patch.object(
                settings,
                "qdrant_path",
                temporary_directory,
             ),
          ):
             try:
                embedding_provider = SimpleNamespace(
                   provider_name="test",
                   model_name="test-model",
                )
                first_store = QdrantVectorStore(
                   embedding_provider=embedding_provider,
                   organization_id="org-test",
                   user_id="user-test",
                   knowledge_base_id="kb-test",
                )
                second_store = QdrantVectorStore(
                   embedding_provider=embedding_provider,
                   organization_id="org-test",
                   user_id="user-test",
                   knowledge_base_id="kb-test",
                )

                self.assertIs(first_store._client, second_store._client)
             finally:
                qdrant_store.close_shared_qdrant_client()


if __name__ == "__main__":
    unittest.main()
