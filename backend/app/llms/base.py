from abc import ABC, abstractmethod
from typing import Any

from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from backend.app.core.config import settings
from backend.app.core.exceptions import ConfigurationError, LLMProviderError
from backend.app.core.logging import get_logger


class BaseLLMProvider(ABC):
    """Common interface implemented by language-model providers."""

    @abstractmethod
    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        """Generate one text response."""

    def generate_structured(
        self, *, system_prompt: str, user_prompt: str,
        schema_name: str, schema: dict[str, Any],
    ) -> str:
        """Use text generation unless the provider supports native schemas."""
        return self.generate(system_prompt=system_prompt, user_prompt=user_prompt)


class SDKLLMProvider(BaseLLMProvider):
    """Shared SDK adapter. Tenacity owns retry scheduling; providers own transport."""

    provider_name: str
    provider_label: str
    settings_prefix: str
    retryable_status_codes = frozenset({408, 429, 500, 502, 503, 504})

    def __init__(self, *, model_name: str | None = None) -> None:
        prefix = self.settings_prefix + "_llm_"
        self.model_name = model_name or getattr(settings, prefix + "model")
        self.max_retries = getattr(settings, prefix + "max_retries")
        self.initial_retry_delay_seconds = getattr(settings, prefix + "initial_retry_delay_seconds")
        self.max_retry_delay_seconds = getattr(settings, prefix + "max_retry_delay_seconds")
        self.max_output_tokens = getattr(settings, prefix + "max_output_tokens")
        self.temperature = getattr(settings, prefix + "temperature")
        self.timeout_seconds = getattr(settings, prefix + "timeout_seconds")
        self.logger = get_logger(type(self).__module__)

    def _api_key(self) -> str:
        key = getattr(settings, self.settings_prefix + "_api_key")
        if key is None:
            raise ConfigurationError(
                message=f"{self.settings_prefix.upper()}_API_KEY is missing from the environment."
            )
        return key.get_secret_value()

    def generate(
        self, *, system_prompt: str, user_prompt: str,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        system_prompt, user_prompt = system_prompt.strip(), user_prompt.strip()
        if not system_prompt:
            raise LLMProviderError(message="The system prompt cannot be empty.")
        if not user_prompt:
            raise LLMProviderError(message="The user prompt cannot be empty.")

        prefix = self.settings_prefix
        self.logger.info(
            f"{prefix}_generation_started", model=self.model_name,
            system_prompt_length=len(system_prompt), user_prompt_length=len(user_prompt),
        )
        response = self._generate_with_retries(
            system_prompt=system_prompt, user_prompt=user_prompt, response_format=response_format,
        )
        output = self._get_text(response)
        finish_reason = self._get_finish_reason(response)
        details = self._details(finish_reason=finish_reason)
        if not isinstance(output, str):
            raise LLMProviderError(
                message=f"{self.provider_label} returned a non-text response.", details=details,
            )
        if not output.strip():
            raise LLMProviderError(
                message=f"{self.provider_label} returned an empty response.", details=details,
            )
        if response_format is not None and finish_reason == "length":
            raise LLMProviderError(
                message="Structured response exceeded the output budget.", details=details,
            )
        output = output.strip()
        self.logger.info(
            f"{prefix}_generation_completed", model=self.model_name, output_length=len(output),
            finish_reason=finish_reason, structured_output=response_format is not None,
        )
        return output

    def _generate_with_retries(self, **kwargs):
        def before_sleep(state):
            error = state.outcome.exception()
            self.logger.warning(
                f"{self.settings_prefix}_generation_retrying", model=self.model_name,
                attempt=state.attempt_number, maximum_attempts=self.max_retries + 1,
                status_code=self._status_code(error), retry_delay_seconds=state.next_action.sleep,
            )

        retry = Retrying(
            retry=retry_if_exception(self._is_retryable),
            stop=stop_after_attempt(self.max_retries + 1),
            wait=wait_exponential(
                multiplier=self.initial_retry_delay_seconds,
                max=self.max_retry_delay_seconds,
            ),
            before_sleep=before_sleep,
            reraise=True,
        )
        try:
            return retry(self._request, **kwargs)
        except Exception as exc:
            details = self._error_details(exc)
            self.logger.error(
                f"{self.settings_prefix}_generation_failed", model=self.model_name,
                status_code=details.get("status_code"), error_type=type(exc).__name__,
            )
            raise LLMProviderError(
                message=f"{self.provider_label} generation failed.", details=details,
            ) from exc

    @abstractmethod
    def _request(self, *, system_prompt: str, user_prompt: str, response_format):
        """Execute exactly one provider request."""

    def _is_retryable(self, exc: BaseException) -> bool:
        return self._status_code(exc) in self.retryable_status_codes

    def _status_code(self, exc: BaseException) -> int | None:
        return self._safe_status_code(
            getattr(getattr(exc, "response", None), "status_code", None)
        )

    def _error_details(self, exc: BaseException) -> dict[str, Any]:
        # Never include provider response bodies, prompts, or exception messages.
        return self._details(status_code=self._status_code(exc), error_type=type(exc).__name__)

    def _details(self, **extra) -> dict[str, Any]:
        return {"provider": self.provider_name, "model": self.model_name, **extra}

    @staticmethod
    def _safe_status_code(value: object) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _get_text(self, response: object):
        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMProviderError(
                message=f"{self.provider_label} returned no choices.", details=self._details(),
            )
        return getattr(choices[0].message, "content", None)

    def _get_finish_reason(self, response: object) -> str | None:
        choices = getattr(response, "choices", None)
        reason = getattr(choices[0], "finish_reason", None) if choices else None
        return str(reason) if reason is not None else None
