import unittest
from unittest.mock import Mock, call

from langchain_core.documents import Document

from backend.app.core.config import Settings, settings
from backend.app.retrieval import RetrievalService
from backend.app.services.rag_factory import get_rag_query_service
from backend.app.services.rag_query import RAGQueryService


class RAGWorkflowFactoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = Mock()
        self.store.similarity_search.return_value = [
            Document(page_content="Access expires after 30 days.",
                     metadata={"document_id": "doc-1", "chunk_id": "c1"})
        ]
        self.retrieval = RetrievalService(vector_store=self.store)
        self.provider = Mock()
        self.provider.generate_structured.return_value = '{"status":"answered","blocks":[{"text":"Access expires after 30 days.","citations":["S1"]}]}'

    def config(self, **overrides):
        return settings.model_copy(update={
            "rag_workflow": "classic",
            "rag_generation_max_context_characters": 24_000,
            "rag_agentic_query_routing_enabled": True,
            "rag_agentic_context_optimizer_enabled": True,
            "rag_agentic_context_max_characters": 16_000,
            "rag_agentic_empty_retry_enabled": False,
            "rag_agentic_evidence_checker_enabled": False,
            "rag_agentic_answer_verifier_enabled": False,
            **overrides,
        })

    def service(self, **overrides):
        return get_rag_query_service(
            retrieval_service=self.retrieval,
            llm_provider=self.provider,
            config=self.config(**overrides),
        )

    def test_default_settings_preserve_classic_behavior(self):
        self.assertEqual(Settings.model_fields["rag_workflow"].default, "classic")
        self.assertEqual(
            Settings.model_fields["rag_generation_max_context_characters"].default, 24_000
        )
        for name in (
            "rag_agentic_empty_retry_enabled",
            "rag_agentic_evidence_checker_enabled",
            "rag_agentic_answer_verifier_enabled",
        ):
            self.assertFalse(Settings.model_fields[name].default)

    async def test_classic_ignores_agentic_flags(self):
        result_service = self.service(
            rag_agentic_empty_retry_enabled=True,
            rag_agentic_evidence_checker_enabled=True,
            rag_agentic_answer_verifier_enabled=True,
        )
        self.assertIsInstance(result_service, RAGQueryService)
        result = await result_service.answer(query="When does access expire?", k=5,
                                             document_id="doc-1")
        self.assertEqual(result.citations, ("S1",))
        self.store.similarity_search.assert_called_once_with(
            "When does access expire?", k=5, document_id="doc-1"
        )
        self.provider.generate.assert_not_called()
        self.provider.generate_structured.assert_called_once()

    def test_generation_budget_passes_through_to_classic(self):
        service = self.service(rag_generation_max_context_characters=1234)
        self.assertEqual(service.generation_service.max_context_characters, 1234)

    async def test_agentic_complex_route_keeps_document_scope(self):
        from backend.app.agents import AgenticRAGService

        self.provider.generate.side_effect = [
            '{"route":"complex"}',
            '{"subqueries":["Hosted access expiry","Private access expiry"]}',
        ]
        service = self.service(rag_workflow="agentic")
        self.assertIsInstance(service, AgenticRAGService)
        state = await service.run_workflow(
            query="Compare access expiration policies", k=5, document_id="doc-1"
        )
        self.assertEqual(state["query_analysis"].route, "complex")
        self.assertEqual(state["retrieval_queries"], (
            "Compare access expiration policies", "Hosted access expiry", "Private access expiry"
        ))
        self.assertEqual(self.store.similarity_search.call_args_list, [
            call(query, k=5, document_id="doc-1") for query in state["retrieval_queries"]
        ])
        self.assertEqual(state["context_optimization"].result.chunks[0].citation_id, "S1")
        self.assertNotIn("evidence_assessment", state)
        self.assertNotIn("answer_verification", state)
        self.assertEqual(self.provider.generate.call_count, 2)
        self.provider.generate_structured.assert_called_once()

    async def test_routing_and_optimization_can_be_disabled(self):
        service = self.service(
            rag_workflow="agentic",
            rag_agentic_query_routing_enabled=False,
            rag_agentic_context_optimizer_enabled=False,
        )
        state = await service.run_workflow(query="When does access expire?")
        self.assertEqual(state["query_analysis"].source, "disabled")
        self.assertNotIn("context_optimization", state)
        self.provider.generate.assert_not_called()
        self.provider.generate_structured.assert_called_once()

    async def test_verifier_is_independent_and_diagnostic(self):
        self.provider.generate_structured.side_effect = [
            '{"status":"answered","blocks":[{"text":"Access expires after 30 days.","citations":["S1"]}]}',
            '{"findings":[{"block_id":"B1","verdict":"unsupported",'
            '"evidence_span_ids":["S1.P1"],"reason":"Fixture verdict."}]}',
        ]
        service = self.service(
            rag_workflow="agentic",
            rag_agentic_query_routing_enabled=False,
            rag_agentic_answer_verifier_enabled=True,
        )
        state = await service.run_workflow(query="When does access expire?")
        self.assertEqual(state["answer_verification"].status, "unsupported")
        self.assertTrue(state["generated_answer"].grounded)
        self.assertNotIn("evidence_assessment", state)
        self.provider.generate.assert_not_called()
        self.assertEqual(self.provider.generate_structured.call_count, 2)
