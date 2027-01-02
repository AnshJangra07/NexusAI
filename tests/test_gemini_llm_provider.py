import pytest

import backend.app.llms.factory as llm_factory
from backend.app.core.exceptions import ConfigurationError


def test_llm_factory_selects_gemini(monkeypatch, fake_llm_provider) -> None:
    monkeypatch.setattr(llm_factory.settings, "llm_provider", "gemini")
    monkeypatch.setattr(
        llm_factory,
        "GeminiLLMProvider",
        lambda: fake_llm_provider,
    )

    assert llm_factory.get_llm_provider() is fake_llm_provider


def test_llm_factory_rejects_unsupported_provider(monkeypatch) -> None:
    monkeypatch.setattr(llm_factory.settings, "llm_provider", "unsupported")

    with pytest.raises(ConfigurationError):
        llm_factory.get_llm_provider()


def test_gemini_sdk_adapter(monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from pydantic import SecretStr

    from backend.app.llms import gemini_ai as gemini_module

    client = Mock()
    client.models.generate_content.return_value = SimpleNamespace(text="  Gemini answer  ")
    monkeypatch.setattr(gemini_module.genai, "Client", Mock(return_value=client))
    monkeypatch.setattr(llm_factory.settings, "gemini_api_key", SecretStr("test-key"))
    provider = gemini_module.GeminiLLMProvider(model_name="test-model")

    assert provider.generate(system_prompt=" system ", user_prompt=" user ") == "Gemini answer"
    request = client.models.generate_content.call_args.kwargs
    assert request["model"] == "test-model"
    assert request["contents"] == "user"
    assert request["config"].system_instruction == "system"
    provider.close()
    client.close.assert_called_once_with()


def test_gemini_unexpected_failure_is_sanitized(monkeypatch) -> None:
    from unittest.mock import Mock

    from pydantic import SecretStr

    from backend.app.core.exceptions import LLMProviderError
    from backend.app.llms import gemini_ai as gemini_module

    client = Mock()
    client.models.generate_content.side_effect = RuntimeError("private prompt")
    monkeypatch.setattr(gemini_module.genai, "Client", Mock(return_value=client))
    monkeypatch.setattr(llm_factory.settings, "gemini_api_key", SecretStr("test-key"))
    provider = gemini_module.GeminiLLMProvider()

    with pytest.raises(LLMProviderError) as exc:
        provider.generate(system_prompt="system", user_prompt="user")
    assert exc.value.details["provider"] == "gemini"
    assert "private prompt" not in str(exc.value.details)
    client.models.generate_content.assert_called_once()
