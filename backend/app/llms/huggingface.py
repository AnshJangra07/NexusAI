import time

from huggingface_hub import InferenceClient

from backend.app.core.config import settings
from backend.app.core.exceptions import (
   ConfigurationError,
   LLMProviderError,
)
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


class HuggingFaceLLMProvider(BaseLLMProvider):
   """
   Hugging Face implementation of the application's
   LLM interface.

   Uses Hugging Face Inference Providers for
   hosted chat completion.
   """

   def __init__(
      self,
      *,
      model_name: str | None = None,
   ) -> None:

      # 1. Validate API key
      if settings.hf_api_key is None:
         raise ConfigurationError(
               message=(
                  "HF_API_KEY is missing from the environment."
               )
         )

      # 2. Load configuration
      self.model_name = (
         model_name or settings.hf_llm_model
      )

      self.max_retries = (
         settings.hf_llm_max_retries
      )

      self.initial_retry_delay_seconds = (
         settings.hf_llm_initial_retry_delay_seconds
      )

      self.max_retry_delay_seconds = (
         settings.hf_llm_max_retry_delay_seconds
      )

      self.max_output_tokens = (
         settings.hf_llm_max_output_tokens
      )

      self.temperature = (
         settings.hf_llm_temperature
      )

      self.timeout_seconds = (
         settings.hf_llm_timeout_seconds
      )

      # 3. Initialize Hugging Face client
      self.client = InferenceClient(
         provider="auto",
         api_key=(
               settings.hf_api_key.get_secret_value()
         ),
         timeout=self.timeout_seconds,
      )

   def generate(
      self,
      *,
      system_prompt: str,
      user_prompt: str,
   ) -> str:
      """Generate one text response using Hugging Face."""

      # 1. Normalize prompts
      normalized_system_prompt = system_prompt.strip()
      normalized_user_prompt = user_prompt.strip()

      # 2. Validate prompts
      if not normalized_system_prompt:
         raise LLMProviderError(
               message="The system prompt cannot be empty."
         )

      if not normalized_user_prompt:
         raise LLMProviderError(
               message="The user prompt cannot be empty."
         )

      logger.info(
         "hf_generation_started",
         model=self.model_name,
         system_prompt_length=len(
               normalized_system_prompt
         ),
         user_prompt_length=len(
               normalized_user_prompt
         ),
      )

      # 3. Generate response
      response = self._generate_with_retries(
         system_prompt=normalized_system_prompt,
         user_prompt=normalized_user_prompt,
      )

      # 4. Extract generated content
      choices = getattr(response, "choices", None)

      if not choices:
         raise LLMProviderError(
               message="Hugging Face returned no choices.",
               details={
                  "provider": "huggingface",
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
               message=(
                  "Hugging Face returned a non-text response."
               ),
               details={
                  "provider": "huggingface",
                  "model": self.model_name,
                  "finish_reason": self._get_finish_reason(
                     response
                  ),
               },
         )

      normalized_output = output_text.strip()

      if not normalized_output:
         raise LLMProviderError(
               message=(
                  "Hugging Face returned an empty response."
               ),
               details={
                  "provider": "huggingface",
                  "model": self.model_name,
                  "finish_reason": self._get_finish_reason(
                     response
                  ),
               },
         )

      # 5. Log successful generation
      logger.info(
         "hf_generation_completed",
         model=self.model_name,
         output_length=len(normalized_output),
      )

      return normalized_output

   def _generate_with_retries(
      self,
      *,
      system_prompt: str,
      user_prompt: str,
   ):
      """Call Hugging Face and retry transient API errors."""

      for attempt in range(self.max_retries + 1):

         try:
               return self.client.chat.completions.create(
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
               )

         except Exception as exc:

               status_code = self._safe_status_code(
                  getattr(
                     getattr(exc, "response", None),
                     "status_code",
                     None,
                  )
               )

               should_retry = (
                  status_code in RETRYABLE_STATUS_CODES
                  and attempt < self.max_retries
               )

               if not should_retry:
                  logger.error(
                     "hf_generation_failed",
                     model=self.model_name,
                     status_code=status_code,
                     error_type=type(exc).__name__,
                  )

                  raise LLMProviderError(
                     message=(
                           "Hugging Face generation failed."
                     ),
                     details={
                           "provider": "huggingface",
                           "model": self.model_name,
                           "status_code": status_code,
                           "error_type": type(exc).__name__,
                     },
                  ) from exc

               # Exponential backoff
               delay = min(
                  (
                     self.initial_retry_delay_seconds
                     * (2 ** attempt)
                  ),
                  self.max_retry_delay_seconds,
               )

               logger.warning(
                  "hf_generation_retrying",
                  model=self.model_name,
                  attempt=attempt + 1,
                  maximum_attempts=self.max_retries + 1,
                  status_code=status_code,
                  retry_delay_seconds=delay,
               )

               time.sleep(delay)

      raise LLMProviderError(
         message=(
               "Hugging Face generation failed after "
               "all retry attempts."
         ),
         details={
               "provider": "huggingface",
               "model": self.model_name,
         },
      )

   @staticmethod
   def _safe_status_code(
      value: object,
   ) -> int | None:
      """Convert an HTTP status code to an integer."""

      try:
         return int(value)
      except (TypeError, ValueError):
         return None

   @staticmethod
   def _get_finish_reason(
      response: object,
   ) -> str | None:
      """Extract the first choice's finish reason."""

      choices = getattr(
         response,
         "choices",
         None,
      )

      if not choices:
         return None

      finish_reason = getattr(
         choices[0],
         "finish_reason",
         None,
      )

      if finish_reason is None:
         return None

      return str(finish_reason)
