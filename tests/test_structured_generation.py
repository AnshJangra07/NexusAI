import json
import unittest
from unittest.mock import AsyncMock, Mock

from backend.app.core.exceptions import GenerationError, LLMProviderError
from backend.app.generation import GroundedAnswerService
from backend.app.generation.service import ABSTENTION_MESSAGE
from backend.app.retrieval import RetrievalResult, RetrievedChunk
from backend.app.retrieval.context import build_source_context
from backend.app.services.rag_query import RAGQueryService


def retrieval():
    chunks = tuple(
        RetrievedChunk(
            citation_id=f"S{i}", rank=i, content=text,
            document_id=f"d{i}", chunk_id=f"c{i}", filename=None,
            page_number=None, metadata={},
        )
        for i, text in enumerate(("Access expires in 30 days.", "Unrelated policy."), 1)
    )
    return RetrievalResult(
        query="When does access expire, and who approves extensions?",
        chunks=chunks, context=build_source_context(chunks),
    )


def response(status, answer="", citations=()):
    return json.dumps({"status": status, "answer": answer, "citations": list(citations)})


class StructuredGenerationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = Mock()
        self.service = GroundedAnswerService(llm_provider=self.provider)

    async def test_valid_answer_and_schema(self):
        self.provider.generate_structured.return_value = response(
            "answered", "Access expires in 30 days [S1].", ["S1"]
        )
        result = await self.service.generate(retrieval_result=retrieval())
        self.assertTrue(result.grounded)
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.citations, ("S1",))
        self.assertEqual(len(result.generation_context), 2)
        self.assertEqual(len(result.sources), 1)
        request = self.provider.generate_structured.call_args.kwargs
        self.assertEqual(request["schema_name"], "grounded_answer")
        self.assertFalse(request["schema"]["additionalProperties"])
        self.assertEqual(set(request["schema"]["required"]), {"status", "answer", "citations"})
        self.provider.generate.assert_not_called()

    async def test_insufficient_evidence_with_nonempty_context(self):
        self.provider.generate_structured.return_value = response("insufficient_evidence")
        ctx = retrieval()
        result = await self.service.generate(retrieval_result=ctx)
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.answer, ABSTENTION_MESSAGE)
        self.assertFalse(result.grounded)
        self.assertEqual(result.citations, ())
        self.assertEqual(result.sources, ())
        self.assertEqual(result.generation_context, ctx.chunks)
        self.provider.generate_structured.assert_called_once()

    async def test_empty_context_does_not_invoke_model(self):
        result = await self.service.generate(
            retrieval_result=RetrievalResult(query="Unknown", chunks=(), context="")
        )
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.generation_context, ())
        self.provider.generate_structured.assert_not_called()

    async def test_partial_cited_answer_displays_limitation(self):
        self.provider.generate_structured.return_value = response(
            "partial", "Access expires in 30 days [ S1 ].", ["S1"]
        )
        answer = await self.service.generate(retrieval_result=retrieval())
        self.assertTrue(answer.grounded)
        self.assertEqual(answer.status, "partial")
        self.assertIn("do not fully answer", answer.answer)
        self.assertEqual(answer.citations, ("S1",))

    async def test_invalid_responses_never_become_abstentions(self):
        for raw in (
            "I cannot answer.",  # malformed legacy output is not an abstention
            response("answered", "Uncited factual claim."),
            response("partial", "Uncited factual claim."),
            response("answered", "Wrong source [S99]", ["S99"]),
            response("answered", "Known source [S1]", ["S1", "S2"]),
            response("answered", "Known source [S1]", ["S1", "S1"]),
            response("insufficient_evidence", "Unsupported factual claim"),
            response("insufficient_evidence", "", ["S1"]),
            response("unknown"),
            '{"status":"answered","answer":"Answer [S1]","citations":"S1"}',
        ):
            self.provider.generate_structured.return_value = raw
            with self.subTest(raw=raw), self.assertRaises(GenerationError):
                await self.service.generate(retrieval_result=retrieval())

    async def test_declared_order_does_not_override_inline_order(self):
        self.provider.generate_structured.return_value = response(
            "answered", "First [S2], then [S1] and repeated [S2].", ["S1", "S2"]
        )
        result = await self.service.generate(retrieval_result=retrieval())
        self.assertEqual(result.citations, ("S2", "S1"))

    async def test_provider_error_stays_error(self):
        self.provider.generate_structured.side_effect = LLMProviderError(
            details={"status_code": 429}
        )
        with self.assertRaises(LLMProviderError):
            await self.service.generate(retrieval_result=retrieval())

    async def test_classic_trace_records_explicit_abstention(self):
        self.provider.generate_structured.return_value = response("insufficient_evidence")
        retrieval_service = Mock()
        retrieval_service.retrieve = AsyncMock(return_value=retrieval())
        service = RAGQueryService(
            retrieval_service=retrieval_service, generation_service=self.service
        )
        result = await service.answer(query="Question", k=2, document_id="d1")
        self.assertFalse(result.grounded)
        self.assertEqual(result.execution_trace.diagnostics["answer_status"], "insufficient_evidence")
        self.assertEqual(len(result.execution_trace.generation_context), 2)
        retrieval_service.retrieve.assert_awaited_once_with(
            query="Question", k=2, document_id="d1"
        )

    async def test_out_of_budget_citation_is_rejected(self):
        service = GroundedAnswerService(llm_provider=self.provider, max_context_characters=40)
        self.provider.generate_structured.return_value = response(
            "answered", "Unselected evidence [S2]", ["S2"]
        )
        with self.assertRaises(GenerationError):
            await service.generate(retrieval_result=retrieval())


if __name__ == "__main__":
    unittest.main()
