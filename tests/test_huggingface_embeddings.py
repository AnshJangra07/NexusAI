import pytest

import backend.app.embeddings.huggingface as huggingface_module
from backend.app.core.exceptions import EmbeddingError
from backend.app.embeddings.huggingface import HuggingFaceEmbeddingProvider


class FakeModel:
    def __init__(self, **kwargs: object) -> None:
        self.options = kwargs

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


def test_huggingface_embedding_provider_uses_deterministic_model(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        huggingface_module,
        "HuggingFaceEmbeddings",
        FakeModel,
    )
    provider = HuggingFaceEmbeddingProvider(model_name="test-model")

    vectors = provider.embed_documents(["alpha", "beta"])
    query_vector = provider.embed_query("query")

    assert vectors == [[5.0, 1.0], [4.0, 1.0]]
    assert query_vector == [5.0, 1.0]
    assert provider.embedding_dimension == 2
    assert provider.model_name == "test-model"


def test_huggingface_embedding_provider_rejects_blank_text(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        huggingface_module,
        "HuggingFaceEmbeddings",
        FakeModel,
    )
    provider = HuggingFaceEmbeddingProvider(model_name="test-model")

    with pytest.raises(EmbeddingError):
        provider.embed_documents(["   "])
