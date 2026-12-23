from backend.app.core.config import settings
from backend.app.core.exceptions import ConfigurationError
from backend.app.llms.base import BaseLLMProvider
from backend.app.llms.gemini_ai import GeminiLLMProvider
from backend.app.llms.groq_provider import GroqLLMProvider
from backend.app.llms.huggingface import HuggingFaceLLMProvider
from backend.app.llms.openai_provider import OpenAILLMProvider


def get_llm_provider() -> BaseLLMProvider:
    """Return the provider selected through environment settings."""

    provider_name = settings.llm_provider.strip().lower()

    if provider_name == "gemini":
        return GeminiLLMProvider()

    if provider_name == "openai":
        return OpenAILLMProvider()

    if provider_name == "huggingface":
        return HuggingFaceLLMProvider()

    if provider_name == "groq":
        return GroqLLMProvider()

    raise ConfigurationError(
        message=(f"Unsupported LLM provider: {settings.llm_provider}"),
        details={
            "supported_providers": [
                "openai",
                "gemini",
                "huggingface",
                "groq",
            ],
        },
    )
