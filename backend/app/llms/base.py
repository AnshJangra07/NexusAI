from abc import ABC, abstractmethod
from typing import Any


class BaseLLMProvider(ABC):
    """Common interface implemented by language-model providers."""

    @abstractmethod
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate one text response."""

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: dict[str, Any],
    ) -> str:
        """Generate structured output when supported by the provider."""

        return self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
