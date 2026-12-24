"""The LLM that DeepEval uses as judge.

EVAL_JUDGE=groq (default) uses GROQ_API_KEY.
EVAL_JUDGE=openai uses OPENAI_API_KEY.
EVAL_JUDGE_MODEL overrides the model name.
"""

import asyncio
import os

from deepeval.models import DeepEvalBaseLLM

from backend.app.core.config import settings


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        super().__init__(model_name)

    def load_model(self):
        from groq import Groq

        if settings.groq_api_key is None:
            raise SystemExit("GROQ_API_KEY is missing in .env")
        # the SDK waits and retries on rate limits (429)
        return Groq(api_key=settings.groq_api_key.get_secret_value(), max_retries=8, timeout=60)

    def generate(self, prompt: str, schema=None):
        extra = {"response_format": {"type": "json_object"}} if schema else {}
        response = self.model.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            **extra,
        )
        text = response.choices[0].message.content
        return schema.model_validate_json(text) if schema else text

    async def a_generate(self, prompt: str, schema=None):
        return await asyncio.to_thread(self.generate, prompt, schema)

    def get_model_name(self) -> str:
        return self.model_name


def judge_name() -> str:
    provider = os.getenv("EVAL_JUDGE", "groq")
    default = "gpt-4o-mini" if provider == "openai" else "openai/gpt-oss-120b"
    return f"{provider}:{os.getenv('EVAL_JUDGE_MODEL', default)}"


def get_judge():
    provider, model_name = judge_name().split(":", 1)
    if provider == "groq":
        return GroqJudge(model_name)
    if provider == "openai":
        from deepeval.models import GPTModel

        if settings.openai_api_key is None:
            raise SystemExit("OPENAI_API_KEY is missing in .env")
        return GPTModel(model=model_name, api_key=settings.openai_api_key.get_secret_value())
    raise SystemExit("EVAL_JUDGE must be 'groq' or 'openai'")
