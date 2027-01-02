import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from langchain_core.documents import Document

from backend.app.core.config import settings
from backend.app.core.exceptions import ConfigurationError, GenerationError, LLMProviderError
from backend.app.generation.prompts import build_grounded_user_prompt
from backend.app.retrieval import RetrievalService
from backend.app.retrieval.context import build_source_context
from backend.app.services.rag_factory import get_rag_query_service
from evals.checkpoint import EvaluationCheckpoint, create_fingerprint
from evals.generation.collect import (
    METRIC,
    PacedProvider,
    collect_question,
    collect_rows,
    select_questions,
    summarize,
)
from evals.models import GoldenQuestion


def question(key="q1", answerable=True):
    return GoldenQuestion(
        question_id=key,
        question_type="basic" if answerable else "info_not_found",
        source_types=("synthetic",),
        question=f"Question {key}?",
        expected_answer="Gold answer that must not enter the production prompt.",
        relevant_document_ids=("doc1",) if answerable else (),
        answer_facts=("Gold fact",) if answerable else (),
    )


def config(workflow="classic"):
    return {"top_k": 2, "workflow": workflow, "dataset_sha256": "fixture"}


class SelectionTests(unittest.TestCase):
    def test_selection_is_reproducible_and_extensible(self):
        questions = [question(f"a{i}") for i in range(5)] + [
            question(f"u{i}", False) for i in range(3)
        ]
        smoke = select_questions(questions, 2, 1, 42)
        full = select_questions(list(reversed(questions)), 5, 3, 42)
        self.assertEqual(smoke, full[:2] + full[5:6])
        self.assertEqual(sum(item.answerable for item in smoke), 2)
        self.assertEqual(len({item.question_id for item in full}), 8)
        for a, u in [(6, 1), (0, 4), (0, 0), (-1, 1)]:
            with self.subTest(a=a, u=u), self.assertRaises(ValueError):
                select_questions(questions, a, u, 42)

    def test_provider_delegates_and_counts_failures(self):
        provider = Mock()
        provider.generate.return_value = "answer"
        provider.generate_structured.side_effect = LLMProviderError(details={"status_code": 429})
        paced = PacedProvider(provider, 0)
        before = paced.snapshot()
        self.assertEqual(paced.generate(system_prompt="system", user_prompt="user"), "answer")
        with self.assertRaises(LLMProviderError):
            paced.generate_structured(
                system_prompt="system", user_prompt="user", schema_name="schema", schema={}
            )
        provider.generate.assert_called_once_with(system_prompt="system", user_prompt="user")
        self.assertEqual(paced.usage_since(before)["provider_calls"], 2)
        self.assertEqual(paced.usage_since(before)["provider_failures"][0]["provider_status_code"],
                         429)


class GenerationCollectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = Mock()
        self.store.similarity_search.return_value = [
            Document(page_content="First source " + "padding " * 120 + "SECRET_SUFFIX",
                     metadata={"document_id": "doc1", "chunk_id": "c1"}),
            Document(page_content="Second, uncited source.",
                     metadata={"document_id": "doc2", "chunk_id": "c2"}),
        ]
        self.llm = Mock()
        self.llm.generate_structured.return_value = '{"status":"answered","blocks":[{"text":"A grounded response.","citations":["S1"]}]}'
        self.provider = PacedProvider(self.llm, 0)

    def build_service(self, workflow="classic", **overrides):
        return get_rag_query_service(
            retrieval_service=RetrievalService(vector_store=self.store),
            llm_provider=self.provider,
            config=settings.model_copy(update={
                "rag_workflow": workflow,
                "rag_generation_max_context_characters": 24_000,
                "rag_agentic_query_routing_enabled": False,
                "rag_agentic_context_optimizer_enabled": True,
                "rag_agentic_context_max_characters": 16_000,
                "rag_agentic_empty_retry_enabled": False,
                "rag_agentic_evidence_checker_enabled": False,
                "rag_agentic_answer_verifier_enabled": False,
                **overrides,
            }),
        )

    async def test_full_context_contains_uncited_sources_and_no_gold_leakage(self):
        service = self.build_service()
        row = await collect_question(service, self.provider, question(), config(), "fp")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(len(row["retrieved_chunks"]), 2)
        self.assertEqual(len(row["generation_context"]), 2)
        self.assertEqual(len(row["cited_sources"]), 1)
        self.assertEqual(row["provider_calls"], 1)
        injected = self.llm.generate_structured.call_args.kwargs["user_prompt"]
        self.assertIn("Second, uncited source.", injected)
        self.assertNotIn(question().expected_answer, injected)
        self.assertNotIn("Gold fact", injected)
        self.assertEqual(row["generation_context"][1]["content"], "Second, uncited source.")

    async def test_exact_truncated_context_not_raw_retrieval(self):
        service = self.build_service(rag_generation_max_context_characters=100)
        result = await service.answer(query="Test", k=2)
        trace = result.execution_trace
        self.assertIn("SECRET_SUFFIX", trace.retrieved_chunks[0].content)
        self.assertNotIn("SECRET_SUFFIX", trace.generation_context[0].content)
        self.assertEqual(len(trace.generation_context), 1)
        actual = self.llm.generate_structured.call_args.kwargs["user_prompt"]
        expected = build_grounded_user_prompt(
            question="Test", context=build_source_context(trace.generation_context)
        )
        self.assertEqual(actual, expected)
        self.assertEqual(len(build_source_context(trace.generation_context)), 100)

    async def test_agentic_trace_reports_optimized_context(self):
        service = self.build_service(
            "agentic", rag_agentic_context_max_characters=100
        )
        self.llm.generate_structured.return_value = '{"status":"answered","blocks":[{"text":"A grounded response.","citations":["S2"]}]}'
        result = await service.answer(query="Test", k=2)
        self.assertEqual(result.execution_trace.workflow, "agentic")
        self.assertEqual(len(result.execution_trace.retrieved_chunks), 2)
        self.assertEqual(len(result.execution_trace.generation_context), 1)
        self.assertEqual(result.execution_trace.generation_context[0].citation_id, "S2")
        self.assertEqual(result.citations, ("S2",))

    async def test_adaptive_direct_uses_classic_context_and_skips_diagnostics(self):
        self.llm.generate.return_value = '{"route":"direct"}'
        service = self.build_service(
            "adaptive", rag_agentic_query_routing_enabled=True,
            rag_agentic_context_max_characters=100,
            rag_agentic_evidence_checker_enabled=True,
            rag_agentic_answer_verifier_enabled=True,
        )
        row = await collect_question(service, self.provider, question(), config("adaptive"), "fp")
        self.assertEqual(row["workflow"], "adaptive")
        self.assertEqual(row["diagnostics"]["execution_path"], "classic")
        self.assertEqual(row["diagnostics"]["verification_status"], "disabled")
        self.assertEqual(row["diagnostics"]["evidence_status"], "disabled")
        self.assertEqual(row["provider_calls"], 2)
        self.assertEqual(row["generation_context"], row["retrieved_chunks"])
        self.assertEqual(summarize([row])["execution_paths"], {"classic": 1, "agentic": 0})
        self.llm.generate_structured.assert_called_once()

    async def test_adaptive_complex_keeps_decomposition_and_verification(self):
        self.llm.generate.side_effect = [
            '{"route":"complex"}', '{"subqueries":["Policy A","Policy B"]}',
        ]
        self.llm.generate_structured.side_effect = [
            '{"status":"answered","blocks":[{"text":"A grounded response.","citations":["S1"]}]}',
            '{"findings":[{"block_id":"B1","verdict":"unsupported",'
            '"evidence_span_ids":["S1.P1"],"reason":"Diagnostic only."}]}',
        ]
        service = self.build_service(
            "adaptive", rag_agentic_query_routing_enabled=True,
            rag_agentic_answer_verifier_enabled=True,
        )
        result = await service.answer(query="Compare policies", k=2, document_id="doc1")
        trace = result.execution_trace
        self.assertEqual(trace.workflow, "adaptive")
        self.assertEqual(trace.diagnostics["execution_path"], "agentic")
        self.assertEqual(len(trace.diagnostics["retrieval_queries"]), 3)
        self.assertEqual(self.llm.generate.call_count, 2)
        self.assertEqual(self.llm.generate_structured.call_count, 2)
        self.assertTrue(result.grounded)
        # The existing scoped retriever receives the filter on every subquery;
        # assert against whichever argument shape the production store uses.
        for call in self.store.similarity_search.call_args_list:
            self.assertEqual(call.kwargs["document_id"], "doc1")

    async def test_adaptive_router_failure_does_not_take_fast_path(self):
        self.llm.generate.return_value = "invalid JSON"
        service = self.build_service(
            "adaptive", rag_agentic_query_routing_enabled=True,
            rag_agentic_context_max_characters=100,
        )
        self.llm.generate_structured.return_value = '{"status":"answered","blocks":[{"text":"A grounded response.","citations":["S2"]}]}'
        result = await service.answer(query="Test", k=2)
        self.assertEqual(result.execution_trace.diagnostics["route_source"], "fallback")
        self.assertEqual(result.execution_trace.diagnostics["execution_path"], "agentic")
        self.assertEqual(len(result.execution_trace.generation_context), 1)

    async def test_adaptive_empty_context_preserves_abstention(self):
        self.store.similarity_search.return_value = []
        self.llm.generate.return_value = '{"route":"direct"}'
        service = self.build_service(
            "adaptive", rag_agentic_query_routing_enabled=True,
        )
        row = await collect_question(
            service, self.provider, question("q2", False), config("adaptive"), "fp"
        )
        self.assertEqual(row["status"], "ok")
        self.assertFalse(row["grounded"])
        self.assertEqual(row["diagnostics"]["execution_path"], "agentic")
        self.assertEqual(row["provider_calls"], 1)
        self.llm.generate_structured.assert_not_called()

    def test_adaptive_requires_router(self):
        with self.assertRaises(ConfigurationError):
            self.build_service("adaptive")

    async def test_generation_error_is_not_a_successful_abstention(self):
        self.llm.generate_structured.return_value = '{"status":"answered","blocks":[{"text":"Uncited factual claim.","citations":[]}]}'
        row = await collect_question(
            self.build_service(), self.provider, question("q2", False), config(), "fp"
        )
        self.assertEqual(row["status"], "generation_error")
        self.assertIsNone(row["actual_output"])
        self.assertIsNone(row["grounded"])
        self.assertEqual(summarize([row])["generation_errors"], 1)
        self.assertEqual(summarize([row])["ungrounded_responses"], 0)

    async def test_nonempty_context_abstention_is_successful_response(self):
        self.llm.generate_structured.return_value = '{"status":"insufficient_evidence","blocks":[]}'
        row = await collect_question(
            self.build_service(), self.provider, question("q2", False), config(), "fp"
        )
        self.assertEqual(row["status"], "ok")
        self.assertFalse(row["grounded"])
        self.assertEqual(row["citations"], [])
        self.assertEqual(len(row["generation_context"]), 2)
        self.assertEqual(row["diagnostics"]["answer_status"], "insufficient_evidence")
        self.assertEqual(row["provider_calls"], 1)

    async def test_empty_context_generates_no_provider_call(self):
        self.store.similarity_search.return_value = []
        row = await collect_question(
            self.build_service(), self.provider, question("q2", False), config(), "fp"
        )
        self.assertEqual(row["status"], "ok")
        self.assertFalse(row["grounded"])
        self.assertEqual(row["generation_context"], [])
        self.assertEqual(row["provider_calls"], 0)
        self.llm.generate_structured.assert_not_called()

    async def test_checkpoint_resume_after_provider_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.jsonl"
            cfg = config()
            fingerprint = create_fingerprint(cfg)
            checkpoint = EvaluationCheckpoint(path, fingerprint)
            service = self.build_service()
            questions = [question("q1"), question("q2")]
            self.llm.generate_structured.side_effect = [
                '{"status":"answered","blocks":[{"text":"A grounded response.","citations":["S1"]}]}', LLMProviderError(details={"status_code": 429})
            ]
            with self.assertRaises(LLMProviderError):
                await collect_rows(service, self.provider, questions, cfg, checkpoint)
            self.assertTrue(checkpoint.is_completed("q1", METRIC))
            self.assertFalse(checkpoint.is_completed("q2", METRIC))

            self.llm.generate_structured.side_effect = None
            checkpoint = EvaluationCheckpoint(path, fingerprint)
            rows = await collect_rows(service, self.provider, questions, cfg, checkpoint)
            self.assertEqual(len(rows), 2)
            self.assertEqual(self.llm.generate_structured.call_count, 3)
            cached = await collect_rows(
                None, None, questions, cfg, EvaluationCheckpoint(path, fingerprint)
            )
            self.assertEqual(json.loads(json.dumps(rows)), cached)
            with self.assertRaises(ValueError):
                EvaluationCheckpoint(path, "different-fingerprint")

    async def test_wrapped_provider_error_remains_retryable(self):
        service = Mock()
        service.answer = AsyncMock(side_effect=GenerationError(details={"error_type": "IOError"}))
        with self.assertRaises(GenerationError):
            await collect_question(service, self.provider, question(), config(), "fp")
