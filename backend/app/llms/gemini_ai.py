from google import genai
from google.genai import errors, types

from backend.app.core.config import settings
from backend.app.llms.base import SDKLLMProvider


class GeminiLLMProvider(SDKLLMProvider):
    """Gemini-specific request and response mapping."""

    provider_name = settings_prefix = "gemini"
    provider_label = "Gemini"

    def __init__(self, *, model_name: str | None = None) -> None:
        super().__init__(model_name=model_name)
        self.client = genai.Client(
            api_key=self._api_key(),
            http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
        )

    def _request(self, *, system_prompt: str, user_prompt: str, response_format):
        return self.client.models.generate_content(
            model=self.model_name, contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                candidate_count=1,
                max_output_tokens=settings.gemini_llm_max_output_tokens,
                temperature=settings.gemini_llm_temperature,
                thinking_config=types.ThinkingConfig(
                    thinking_budget=settings.gemini_llm_thinking_budget,
                ),
            ),
        )

    def _status_code(self, exc: BaseException) -> int | None:
        if isinstance(exc, errors.APIError):
            return self._safe_status_code(getattr(exc, "code", None))
        return None

    def _get_text(self, response: object):
        return getattr(response, "text", None)

    def _get_finish_reason(self, response: object) -> str | None:
        candidates = getattr(response, "candidates", None)
        reason = getattr(candidates[0], "finish_reason", None) if candidates else None
        return str(reason) if reason is not None else None

    def close(self) -> None:
        self.client.close()
