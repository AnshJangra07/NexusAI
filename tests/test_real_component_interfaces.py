import importlib

import pytest

MODULES = (
    "backend.app.ingestion.loaders.pdf_loader",
    "backend.app.ingestion.parsers.pdf_parser",
    "backend.app.ingestion.processors.text_cleaner",
    "backend.app.ingestion.processors.chunker",
    "backend.app.embeddings.huggingface",
    "backend.app.embeddings.factory",
    "backend.app.vectorstores.chroma_store",
    "backend.app.vectorstores.factory",
)


@pytest.mark.parametrize("module_path", MODULES)
def test_component_module_imports(module_path: str) -> None:
    module = importlib.import_module(module_path)

    assert module.__name__ == module_path
