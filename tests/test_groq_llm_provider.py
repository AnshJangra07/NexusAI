from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from groq import BadRequestError
from pydantic import SecretStr

import backend.app.llms.factory as factory_module
import backend.app.llms.groq_provider as groq_module
from backend.app.core.config import settings
from backend.app.core.exceptions import ConfigurationError, LLMProviderError
from backend.app.llms.groq_provider import GroqLLMProvider


def test_generate_uses_groq_chat_completion(monkeypatch) -> None:
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="  Groq response  "),
                finish_reason="stop",
            )
        ]
    )
    groq_client_class = Mock(return_value=client)
    monkeypatch.setattr(groq_module, "Groq", groq_client_class)
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("test-key"))
    monkeypatch.setattr(settings, "groq_llm_model", "test-model")
    provider = GroqLLMProvider()

    result = provider.generate(
        system_prompt="  system prompt  ",
        user_prompt="  user prompt  ",
    )

    assert result == "Groq response"
    client.chat.completions.create.assert_called_once_with(
        model="test-model",
        messages=[
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "user prompt"},
        ],
        max_tokens=settings.groq_llm_max_output_tokens,
        temperature=settings.groq_llm_temperature,
    )
    provider.close()
    client.close.assert_called_once_with()


def test_generate_structured_uses_native_schema_for_supported_model(monkeypatch) -> None:
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"scope_complete":true,"requirements":[]}'),
                finish_reason="stop",
            )
        ]
    )
    groq_client_class = Mock(return_value=client)
    monkeypatch.setattr(groq_module, "Groq", groq_client_class)
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("test-key"))

    provider = GroqLLMProvider(model_name="openai/gpt-oss-120b")
    result = provider.generate_structured(
        system_prompt="system",
        user_prompt="user",
        schema_name="evidence_assessment",
        schema={"type": "object", "properties": {}, "required": []},
    )

    assert result.startswith("{")
    client.chat.completions.create.assert_called_once()
    assert client.chat.completions.create.call_args.kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "evidence_assessment",
            "strict": True,
            "schema": {"type": "object", "properties": {}, "required": []},
        },
    }


def test_missing_api_key_raises_configuration_error(monkeypatch) -> None:
    groq_client_class = Mock()
    monkeypatch.setattr(groq_module, "Groq", groq_client_class)
    monkeypatch.setattr(settings, "groq_api_key", None)

    with pytest.raises(ConfigurationError):
        GroqLLMProvider()

    groq_client_class.assert_not_called()


def test_factory_selects_groq(monkeypatch) -> None:
    expected_provider = object()
    provider_class = Mock(return_value=expected_provider)
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(factory_module, "GroqLLMProvider", provider_class)

    provider = factory_module.get_llm_provider()

    assert provider is expected_provider
    provider_class.assert_called_once_with()


def test_groq_schema_rejection_preserves_only_safe_code(monkeypatch) -> None:
    client = Mock()
    client.chat.completions.create.side_effect = BadRequestError(
        "Bad structured response",
        response=httpx.Response(400, request=httpx.Request("POST", "https://example.test")),
        body={"error": {"code": "json_validate_failed", "failed_generation": "private content"}},
    )
    monkeypatch.setattr(groq_module, "Groq", Mock(return_value=client))
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("test-key"))
    provider = GroqLLMProvider(model_name="openai/gpt-oss-120b")

    with pytest.raises(LLMProviderError) as error:
        provider.generate(system_prompt="system", user_prompt="user")
    assert error.value.details["provider_error_code"] == "json_validate_failed"
    assert error.value.details["status_code"] == 400
    assert "private content" not in str(error.value.details)
    client.chat.completions.create.assert_called_once()
