import time
from typing import Any

from groq import (
    APIConnectionError,
    APIError,
    Groq,
)

from backend.app.core.config import settings
from backend.app.core.exceptions import (
    ConfigurationError,
    LLMProviderError,
)
from backend.app.core.langfuse_tracing import trace_groq_call
from backend.app.core.logging import get_logger
from backend.app.llms.base import BaseLLMProvider

logger = get_logger(__name__)


RETRYABLE_STATUS_CODES = {
    408,
    429,
    500,
    502,
    503,
    504,
}


class GroqLLMProvider(BaseLLMProvider):
    """Groq implementation of the application's LLM interface."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
    ) -> None:
        if settings.groq_api_key is None:
            raise ConfigurationError(message="GROQ_API_KEY is missing from the environment.")

        self.model_name = model_name or settings.groq_llm_model
        self.max_retries = settings.groq_llm_max_retries
        self.initial_retry_delay_seconds = settings.groq_llm_initial_retry_delay_seconds
        self.max_retry_delay_seconds = settings.groq_llm_max_retry_delay_seconds
        self.max_output_tokens = settings.groq_llm_max_output_tokens
        self.temperature = settings.groq_llm_temperature

        self.client = Groq(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout=settings.groq_llm_timeout_seconds,
            max_retries=0,
        )

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Generate one text response using Groq."""

        normalized_system_prompt = system_prompt.strip()
        normalized_user_prompt = user_prompt.strip()

        if not normalized_system_prompt:
            raise LLMProviderError(message="The system prompt cannot be empty.")

        if not normalized_user_prompt:
            raise LLMProviderError(message="The user prompt cannot be empty.")

        logger.info(
            "groq_generation_started",
            model=self.model_name,
            system_prompt_length=len(normalized_system_prompt),
            user_prompt_length=len(normalized_user_prompt),
        )

        response = self._generate_with_retries(
            system_prompt=normalized_system_prompt,
            user_prompt=normalized_user_prompt,
            response_format=response_format,
        )

        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMProviderError(
                message="Groq returned no choices.",
                details={
                    "provider": "groq",
                    "model": self.model_name,
                },
            )

        output_text = getattr(
            choices[0].message,
            "content",
            None,
        )
        if not isinstance(output_text, str):
            raise LLMProviderError(
                message="Groq returned a non-text response.",
                details={
                    "provider": "groq",
                    "model": self.model_name,
                    "finish_reason": self._get_finish_reason(response),
                },
            )

        normalized_output = output_text.strip()
        if not normalized_output:
            raise LLMProviderError(
                message="Groq returned an empty response.",
                details={
                    "provider": "groq",
                    "model": self.model_name,
                    "finish_reason": self._get_finish_reason(response),
                },
            )

        finish_reason = self._get_finish_reason(response)

        if response_format is not None and finish_reason == "length":
            raise LLMProviderError(
                message="Structured response exceeded the output budget.",
                details={
                    "provider": "groq",
                    "model": self.model_name,
                    "finish_reason": finish_reason,
                },
            )

        logger.info(
            "groq_generation_completed",
            model=self.model_name,
            output_length=len(normalized_output),
            finish_reason=finish_reason,
            structured_output=response_format is not None,
        )

        return normalized_output

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: dict[str, Any],
    ) -> str:
        if self.model_name not in {
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        }:
            return super().generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema_name=schema_name,
                schema=schema,
            )

        return self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        )

    def _generate_with_retries(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
    ):
        """Call Groq, retrying transient API and connection errors."""

        request_options = {}

        if self.model_name.startswith("openai/gpt-oss-"):
            request_options["reasoning_effort"] = (
                settings.groq_llm_reasoning_effort
            )

        if response_format is not None:
            request_options["response_format"] = response_format

        for attempt in range(self.max_retries + 1):
            try:
                return trace_groq_call(
                    self.model_name,
                    self.client.chat.completions.create,
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                    max_tokens=self.max_output_tokens,
                    temperature=self.temperature,
                    **request_options,
                )
            except APIError as exc:
                status_code = self._safe_status_code(getattr(exc, "status_code", None))
                body = getattr(exc, "body", None)
                error = body.get("error", body) if isinstance(body, dict) else {}
                # Retain only the recognized safe code, not generated text or prompts.
                provider_error_code = (
                    "json_validate_failed"
                    if isinstance(error, dict) and error.get("code") == "json_validate_failed"
                    else None
                )
                retryable = (
                    isinstance(exc, APIConnectionError) or status_code in RETRYABLE_STATUS_CODES
                )

                if not retryable or attempt >= self.max_retries:
                    logger.error(
                        "groq_generation_failed",
                        model=self.model_name,
                        status_code=status_code,
                        error_type=type(exc).__name__,
                    )
                    raise LLMProviderError(
                        message="Groq generation failed.",
                        details={
                            "provider": "groq",
                            "model": self.model_name,
                            "status_code": status_code,
                            "provider_error_code": provider_error_code,
                            "error_type": type(exc).__name__,
                        },
                    ) from exc

                delay = min(
                    self.initial_retry_delay_seconds * (2**attempt),
                    self.max_retry_delay_seconds,
                )
                logger.warning(
                    "groq_generation_retrying",
                    model=self.model_name,
                    attempt=attempt + 1,
                    maximum_attempts=self.max_retries + 1,
                    status_code=status_code,
                    retry_delay_seconds=delay,
                )
                time.sleep(delay)

        raise LLMProviderError(
            message="Groq generation failed after all retry attempts.",
            details={
                "provider": "groq",
                "model": self.model_name,
            },
        )

    @staticmethod
    def _safe_status_code(value: object) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _get_finish_reason(response: object) -> str | None:
        choices = getattr(response, "choices", None)
        if not choices:
            return None

        finish_reason = getattr(choices[0], "finish_reason", None)
        if finish_reason is None:
            return None

        return str(finish_reason)

    def close(self) -> None:
        """Close the underlying Groq client."""

        self.client.close()
