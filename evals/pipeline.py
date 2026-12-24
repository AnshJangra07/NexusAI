"""Runs NexusAI's real retrieval + generation services for one question."""

import asyncio
import time

from backend.app.core.config import settings
from backend.app.core.exceptions import GenerationError
from backend.app.generation.service import GroundedAnswerService
from backend.app.llms.factory import get_llm_provider
from backend.app.retrieval import RetrievalService
from evals.config import get_eval_store


class RecordingLLM:
    """Keeps the raw model output, even when NexusAI rejects it."""

    def __init__(self, provider) -> None:
        self.provider = provider
        self.last_output = ""

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.last_output = self.provider.generate(
            system_prompt=system_prompt, user_prompt=user_prompt
        )
        return self.last_output


class EvalPipeline:
    def __init__(self) -> None:
        self.llm = RecordingLLM(get_llm_provider())
        self.retrieval = RetrievalService(
            vector_store=get_eval_store(), default_k=settings.retrieval_top_k, max_k=20
        )
        self.generation = GroundedAnswerService(llm_provider=self.llm)

    def invoke(self, question: str) -> dict:
        return asyncio.run(self._invoke(question))

    async def _invoke(self, question: str) -> dict:
        started = time.perf_counter()
        self.llm.last_output = ""
        retrieved = await self.retrieval.retrieve(query=question)
        rejected = False
        try:
            answer = (await self.generation.generate(retrieval_result=retrieved)).answer
        except GenerationError:
            # e.g. no citations: the app would show the user an error here
            if not self.llm.last_output:
                raise
            answer, rejected = self.llm.last_output, True
        return {
            "answer": answer,
            "context": [chunk.content for chunk in retrieved.chunks],
            "rejected": rejected,
            "latency_ms": (time.perf_counter() - started) * 1000,
        }
