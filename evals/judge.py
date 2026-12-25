
import asyncio
import json
import logging
import os
import time

from pathlib import Path
from typing import Type

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv
from groq import (
   Groq,
   RateLimitError,
   APIConnectionError,
   APITimeoutError,
   InternalServerError,
)
from pydantic import BaseModel


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

logger = logging.getLogger(__name__)


class GroqJudge(DeepEvalBaseLLM):

   def __init__(
      self,
      model_name: str | None = None,
      max_retries: int | None = None,
      request_interval: float | None = None,
   ):

      self.model_name = model_name or os.environ[
         "EVAL_JUDGE_MODEL"
      ]

      self.max_retries = (
         max_retries
         if max_retries is not None
         else int(
               os.getenv("EVAL_JUDGE_MAX_RETRIES", "5")
         )
      )

      self.request_interval = (
         request_interval
         if request_interval is not None
         else float(
               os.getenv("EVAL_JUDGE_REQUEST_INTERVAL", "3")
         )
      )

      self.client = Groq(
         api_key=os.environ["EVAL_GROQ_API_KEY"],
         max_retries=0,
         timeout=90.0,
      )

      self.reasoning_effort = os.getenv(
         "EVAL_JUDGE_REASONING_EFFORT",
         "low",
      )

      self.last_request_time = 0.0

      self.total_requests = 0
      self.total_prompt_tokens = 0
      self.total_completion_tokens = 0

      self.total_reasoning_tokens = 0

      super().__init__(model_name=self.model_name)

   def load_model(self):
      return self.client

   def get_model_name(self):
      return f"Groq/{self.model_name}"

   def _wait_for_request_slot(self):

      elapsed = (
         time.monotonic() - self.last_request_time
      )

      remaining = self.request_interval - elapsed

      if remaining > 0:
         time.sleep(remaining)

   def _retry_delay(self, error, attempt):

      delay = min(120, 5 * (2 ** attempt))

      response = getattr(error, "response", None)

      if response is not None:

         retry_after = response.headers.get(
               "retry-after"
         )

         if retry_after:

               try:
                  delay = max(
                     delay,
                     float(retry_after),
                  )
               except ValueError:
                  pass

      return delay

   def generate(
      self,
      prompt: str,
      schema: Type[BaseModel] | None = None,
   ):

      messages = []

      if schema is not None:

         schema_json = json.dumps(
               schema.model_json_schema(),
               ensure_ascii=False,
         )

         messages.append({
               "role": "system",
               "content": (
                  "Return only a valid JSON object "
                  "matching this JSON schema. "
                  "Do not include markdown fences "
                  "or extra commentary.\n"
                  f"{schema_json}"
               ),
         })

      messages.append({
         "role": "user",
         "content": prompt,
      })

      request = {
         "model": self.model_name,
         "messages": messages,
         "temperature": 0,
      }

      if self.model_name.startswith("openai/gpt-oss-"):
         request["reasoning_effort"] = (
            self.reasoning_effort
         )

      if schema is not None:
         request["response_format"] = {
               "type": "json_object"
         }

      for attempt in range(self.max_retries + 1):

         self._wait_for_request_slot()

         try:

               self.last_request_time = time.monotonic()
               self.total_requests += 1

               response = (
                  self.client.chat.completions.create(
                     **request
                  )
               )

               if response.usage:

                  self.total_prompt_tokens += (
                     response.usage.prompt_tokens
                  )

                  self.total_completion_tokens += (
                     response.usage.completion_tokens
                  )

                  details = getattr(
                     response.usage,
                     "completion_tokens_details",
                     None,
                  )

                  self.total_reasoning_tokens += (
                     getattr(
                        details,
                        "reasoning_tokens",
                        0,
                     )
                     or 0
                  )

               content = (
                  response.choices[0].message.content
               )

               if not content:
                  raise ValueError(
                     "Judge returned an empty response."
                  )

               if schema is not None:
                  return schema.model_validate_json(
                     content
                  )

               return content

         except (
               RateLimitError,
               APIConnectionError,
               APITimeoutError,
               InternalServerError,
         ) as exc:

               if attempt >= self.max_retries:
                  raise

               delay = self._retry_delay(
                  exc,
                  attempt,
               )

               logger.warning(
                  "Judge request failed: %s. "
                  "Retrying in %.1f seconds (%s/%s).",
                  type(exc).__name__,
                  delay,
                  attempt + 1,
                  self.max_retries,
               )

               time.sleep(delay)

   async def a_generate(
      self,
      prompt: str,
      schema: Type[BaseModel] | None = None,
   ):

      return await asyncio.to_thread(
         self.generate,
         prompt,
         schema,
      )

   def usage_summary(self):

      return {
         "requests": self.total_requests,
         "prompt_tokens": self.total_prompt_tokens,
         "completion_tokens": (
               self.total_completion_tokens
         ),
         "reasoning_tokens": self.total_reasoning_tokens,
         "total_tokens": (
               self.total_prompt_tokens
               + self.total_completion_tokens
         ),
      }
