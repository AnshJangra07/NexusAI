from huggingface_hub import InferenceClient

from backend.app.llms.base import SDKLLMProvider


class HuggingFaceLLMProvider(SDKLLMProvider):
    """Hugging Face hosted completion transport."""

    provider_name = "huggingface"
    settings_prefix = "hf"
    provider_label = "Hugging Face"

    def __init__(self, *, model_name: str | None = None) -> None:
        super().__init__(model_name=model_name)
        self.client = InferenceClient(
            provider="auto", api_key=self._api_key(), timeout=self.timeout_seconds,
        )

    def _request(self, *, system_prompt: str, user_prompt: str, response_format):
        return self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=self.max_output_tokens, temperature=self.temperature,
        )
