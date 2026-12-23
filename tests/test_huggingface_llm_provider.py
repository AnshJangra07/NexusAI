import pytest

import backend.app.llms.factory as llm_factory
from backend.app.core.exceptions import ConfigurationError


def test_llm_factory_selects_huggingface(
    monkeypatch,
    fake_llm_provider,
) -> None:
    monkeypatch.setattr(llm_factory.settings, "llm_provider", "huggingface")
    monkeypatch.setattr(
        llm_factory,
        "HuggingFaceLLMProvider",
        lambda: fake_llm_provider,
    )

    assert llm_factory.get_llm_provider() is fake_llm_provider


def test_llm_factory_reports_unsupported_provider(monkeypatch) -> None:
    monkeypatch.setattr(llm_factory.settings, "llm_provider", "not-a-provider")

    with pytest.raises(ConfigurationError):
        llm_factory.get_llm_provider()
