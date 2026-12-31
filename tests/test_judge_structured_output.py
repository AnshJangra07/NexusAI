"""Offline regression for the Groq judge adapter; run in the eval environment."""
import unittest
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

from pydantic import BaseModel, ValidationError

try:
    from evals.judge import GroqJudge, judge_response_format, strict_response_schema
except ModuleNotFoundError as exc:
    if exc.name in {"deepeval", "groq", "dotenv"}:
        raise unittest.SkipTest("Run in the dedicated DeepEval environment.") from exc
    raise


class Finding(BaseModel):
    verdict: Literal["supported"]
    reason: str | None = None


class Verdicts(BaseModel):
    findings: list[Finding]


class Score(BaseModel):
    score: float
    reason: str


def mock_judge(model="openai/gpt-oss-120b"):
    # The test exercises actual request construction without an API key or network.
    judge = object.__new__(GroqJudge)
    judge.model_name = model
    judge.max_retries = 0
    judge.reasoning_effort = "low"
    judge.request_interval = 0
    judge.last_request_time = 0
    judge.total_requests = 0
    judge.total_prompt_tokens = 0
    judge.total_completion_tokens = 0
    judge.total_reasoning_tokens = 0
    judge.client = Mock()
    return judge


def completion(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                 finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=2)),
    )


class JudgeStructuredOutputTests(unittest.TestCase):
    def test_nested_schema_is_closed_without_changing_original(self):
        original = Verdicts.model_json_schema()
        result = strict_response_schema(original)
        self.assertFalse(result["additionalProperties"])
        self.assertEqual(result["required"], ["findings"])
        child = result["$defs"]["Finding"]
        self.assertFalse(child["additionalProperties"])
        self.assertEqual(set(child["required"]), {"verdict", "reason"})
        self.assertEqual(child["properties"]["verdict"]["enum"], ["supported"])
        self.assertNotIn("default", child["properties"]["reason"])
        self.assertIn({"type": "null"}, child["properties"]["reason"]["anyOf"])
        self.assertNotIn("additionalProperties", original)
        self.assertIn("default", original["$defs"]["Finding"]["properties"]["reason"])

    def test_gpt_oss_uses_strict_schema_and_validates_response(self):
        judge = mock_judge()
        judge.client.chat.completions.create.return_value = completion(
            '{"score": 8, "reason": "Correct"}'
        )
        score = judge.generate("Evaluate answer.", Score)
        self.assertIsInstance(score, Score)
        self.assertEqual(score.score, 8)
        request = judge.client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["response_format"]["type"], "json_schema")
        self.assertTrue(request["response_format"]["json_schema"]["strict"])
        self.assertEqual(request["response_format"]["json_schema"]["schema"]["required"],
                         ["score", "reason"])
        self.assertEqual(judge.usage_summary()["total_tokens"], 30)
        self.assertEqual(judge.usage_summary()["requests"], 1)

    def test_non_supported_model_keeps_json_mode(self):
        judge = mock_judge("llama-3.3-70b-versatile")
        judge.client.chat.completions.create.return_value = completion(
            '{"score": 8, "reason": "Correct"}'
        )
        judge.generate("Evaluate answer.", Score)
        request = judge.client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertIn("score", request["messages"][0]["content"])
        self.assertNotIn("reasoning_effort", request)

    def test_dynamic_dictionary_falls_back_without_losing_fields(self):
        class Mapping(BaseModel):
            values: dict[str, str]

        result = judge_response_format("openai/gpt-oss-120b", Mapping.model_json_schema())
        self.assertEqual(result, {"type": "json_object"})

    def test_plain_text_does_not_force_a_schema(self):
        judge = mock_judge()
        judge.client.chat.completions.create.return_value = completion("plain text")
        self.assertEqual(judge.generate("Reply."), "plain text")
        self.assertNotIn("response_format", judge.client.chat.completions.create.call_args.kwargs)

    def test_truncated_or_invalid_output_is_not_a_score(self):
        judge = mock_judge()
        judge.client.chat.completions.create.return_value = completion(
            '{"score": 8, "reason": "Correct"}', finish_reason="length"
        )
        with self.assertRaisesRegex(ValueError, "truncated"):
            judge.generate("Evaluate.", Score)
        judge.client.chat.completions.create.return_value = completion('{"score": 8}')
        with self.assertRaises(ValidationError):
            judge.generate("Evaluate.", Score)
        self.assertEqual(judge.usage_summary()["requests"], 2)


if __name__ == "__main__":
    unittest.main()
