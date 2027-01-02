from typing import Any

from groq import APIConnectionError, APIError, Groq

from backend.app.core.config import settings
from backend.app.core.langfuse_tracing import trace_groq_call
from backend.app.llms.base import SDKLLMProvider


class GroqLLMProvider(SDKLLMProvider):
    """Groq transport with native GPT-OSS schemas and metadata-only tracing."""

    provider_name = settings_prefix = "groq"
    provider_label = "Groq"

    def __init__(self, *, model_name: str | None = None) -> None:
        super().__init__(model_name=model_name)
        self.client = Groq(
            api_key=self._api_key(), timeout=self.timeout_seconds, max_retries=0,
        )

    def generate_structured(
        self, *, system_prompt: str, user_prompt: str,
        schema_name: str, schema: dict[str, Any],
    ) -> str:
        if self.model_name not in {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}:
            return super().generate_structured(
                system_prompt=system_prompt, user_prompt=user_prompt,
                schema_name=schema_name, schema=schema,
            )
        return self.generate(
            system_prompt=system_prompt, user_prompt=user_prompt,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        )

    def _request(self, *, system_prompt: str, user_prompt: str, response_format):
        options = {}
        if self.model_name.startswith("openai/gpt-oss-"):
            options["reasoning_effort"] = settings.groq_llm_reasoning_effort
        if response_format is not None:
            options["response_format"] = response_format
        return trace_groq_call(
            self.model_name, self.client.chat.completions.create, model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=self.max_output_tokens, temperature=self.temperature, **options,
        )

    def _status_code(self, exc: BaseException) -> int | None:
        return self._safe_status_code(getattr(exc, "status_code", None))

    def _is_retryable(self, exc: BaseException) -> bool:
        return isinstance(exc, APIError) and (
            isinstance(exc, APIConnectionError) or super()._is_retryable(exc)
        )

    def _error_details(self, exc: BaseException) -> dict[str, Any]:
        details = super()._error_details(exc)
        body = getattr(exc, "body", None)
        error = body.get("error", body) if isinstance(body, dict) else {}
        details["provider_error_code"] = (
            "json_validate_failed"
            if isinstance(error, dict) and error.get("code") == "json_validate_failed"
            else None
        )
        return details

    def close(self) -> None:
        self.client.close()
