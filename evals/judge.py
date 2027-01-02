
import asyncio
import json
import logging
import os
import time

from copy import deepcopy

from pathlib import Path
from typing import Type

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv
from groq import (
   Groq,
   BadRequestError,
   RateLimitError,
   APIConnectionError,
   APITimeoutError,
   InternalServerError,
)
from pydantic import BaseModel


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

logger = logging.getLogger(__name__)


STRICT_SCHEMA_MODELS = {
   "openai/gpt-oss-120b",
   "openai/gpt-oss-20b",
}


def strict_response_schema(schema: dict) -> dict:
   """Close Pydantic object schemas for Groq structured outputs.

   Strict mode requires every property to be required, including properties
   whose type permits null. Preserve types and constraints for final validation.
   Do not silently turn arbitrary dictionaries into closed empty objects.
   """
   result = deepcopy(schema)

   def visit(node: dict) -> None:
      node.pop("default", None)
      if "const" in node:
         node["enum"] = [node.pop("const")]

      if node.get("type") == "object" or "properties" in node:
         properties = node.get("properties")
         if not isinstance(properties, dict) or node.get(
            "additionalProperties"
         ) not in (None, False):
            raise ValueError("Open-ended object is not supported in strict mode.")

         node["additionalProperties"] = False
         node["required"] = list(properties)
         for child in properties.values():
            visit(child)

      for key in ("$defs", "definitions"):
         for child in node.get(key, {}).values():
            visit(child)

      if isinstance(node.get("items"), dict):
         visit(node["items"])

      for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
         for child in node.get(key, []):
            visit(child)

   if result.get("type") != "object":
      raise ValueError("Strict response schema must have an object at its root.")

   visit(result)
   return result


def judge_response_format(model_name: str, schema: dict) -> dict:
   if model_name in STRICT_SCHEMA_MODELS:
      try:
         normalized = strict_response_schema(schema)
      except ValueError:
         # Preserve legacy support for schemas that cannot be closed safely.
         logger.warning("Judge schema is not compatible with strict mode; using JSON object mode.")
      else:
         return {
            "type": "json_schema",
            "json_schema": {
               "name": "judge_response",
               "strict": True,
               "schema": normalized,
            },
         }
   return {"type": "json_object"}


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
      *,
      _force_json_object: bool = False,
   ):

      messages = []
      response_format = None

      if schema is not None:

         raw_schema = schema.model_json_schema()
         response_format = (
            {"type": "json_object"}
            if _force_json_object
            else judge_response_format(self.model_name, raw_schema)
         )
         if response_format["type"] == "json_schema":
            instruction = (
               "Return only the JSON object matching the supplied response schema. "
               "Do not include markdown fences or extra commentary."
            )
         else:
            instruction = (
               "Return only a valid JSON object matching this JSON schema. "
               "Do not include markdown fences or extra commentary.\n"
               + json.dumps(raw_schema, ensure_ascii=False)
            )

         messages.append({
               "role": "system",
               "content": instruction,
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

      if response_format is not None:
         request["response_format"] = response_format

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

               choice = response.choices[0]
               if getattr(choice, "finish_reason", None) == "length":
                  raise ValueError("Judge response was truncated.")

               content = choice.message.content

               if not content:
                  raise ValueError(
                     "Judge returned an empty response."
                  )

               if schema is not None:
                  return schema.model_validate_json(
                     content
                  )

               return content

         except BadRequestError as exc:
               # Log the provider's error code, not prompts or generated text.
               body = exc.body if isinstance(exc.body, dict) else {}
               error = body.get("error", body)
               code = error.get("code") if isinstance(error, dict) else None
               logger.error(
                  "Judge bad request: status=%s code=%s format=%s",
                  exc.status_code, code,
                  response_format["type"] if response_format else "text",
               )
               # An invalid request is not a transient rate limit.
               if (
                  code == "json_validate_failed"
                  and schema is not None
                  and response_format is not None
                  and response_format["type"] == "json_schema"
                  and not _force_json_object
               ):
                  logger.warning(
                     "Strict schema failed. Retrying in JSON object mode."
                  )
                  return self.generate(
                     prompt,
                     schema,
                     _force_json_object=True,
                  )
               raise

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
