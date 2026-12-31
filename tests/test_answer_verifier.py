import json
import unittest
from dataclasses import replace
from unittest.mock import Mock

from backend.app.agents.answer_verifier import AnswerVerifier
from backend.app.core.exceptions import LLMProviderError
from backend.app.generation import GroundedAnswer
from backend.app.retrieval import RetrievedChunk


def source(citation_id="S1", content="Contractor access expires after 30 days."):
    return RetrievedChunk(
        citation_id=citation_id,
        rank=int(citation_id[1:]),
        content=content,
        document_id="doc-" + citation_id,
        chunk_id="chunk-" + citation_id,
        filename="policy.txt",
        page_number=None,
        metadata={},
    )


def grounded_answer(text="Access expires after 30 days. [S1]", sources=None):
    sources = (source(),) if sources is None else sources
    return GroundedAnswer(
        query="When does contractor access expire?",
        answer=text,
        citations=tuple(chunk.citation_id for chunk in sources),
        sources=sources,
        grounded=True,
    )


def finding(block="B1", verdict="supported", spans=None):
    return {
        "block_id": block,
        "verdict": verdict,
        "evidence_span_ids": ["S1.P1"] if spans is None else spans,
        "reason": "Fixture verdict.",
    }


class AnswerVerifierTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = Mock()
        self.verifier = AnswerVerifier(llm_provider=self.provider)

    def respond(self, *findings):
        self.provider.generate_structured.return_value = json.dumps({
            "findings": findings
        })

    async def test_supported_answer(self):
        self.respond(finding())
        result = await self.verifier.verify(grounded_answer())
        self.assertEqual(result.status, "verified")
        self.assertEqual(result.findings[0].evidence_citations, ("S1",))
        self.provider.generate_structured.assert_called_once()

    async def test_unsupported_claim(self):
        self.respond(finding(verdict="unsupported"))
        result = await self.verifier.verify(
            grounded_answer("Access expires after 60 days. [S1]")
        )
        self.assertEqual(result.status, "unsupported")

    async def test_mixed_blocks_are_not_verified(self):
        self.respond(finding(), finding("B2", "unsupported", []))
        result = await self.verifier.verify(
            grounded_answer("Access expires after 30 days. [S1]\n"
                            "Extensions are automatically approved. [S1]")
        )
        self.assertEqual(result.status, "unsupported")

    async def test_nonfactual_heading_allowed(self):
        self.respond(finding(verdict="non_factual", spans=[]), finding("B2"))
        result = await self.verifier.verify(
            grounded_answer("**Policy**\nAccess expires after 30 days. [S1]")
        )
        self.assertEqual(result.status, "verified")

    async def test_incomplete_duplicate_or_foreign_block_ids(self):
        answer = grounded_answer("Expiry is 30 days. [S1]\nOther claim. [S1]")
        for findings in [(finding(),), (finding(), finding()), (finding(), finding("B9"))]:
            with self.subTest(findings=findings):
                self.respond(*findings)
                result = await self.verifier.verify(answer)
                self.assertEqual((result.status, result.source), ("unknown", "fallback"))

    async def test_invalid_span(self):
        self.respond(finding(spans=["S99.P1"]))
        result = await self.verifier.verify(grounded_answer())
        self.assertEqual((result.status, result.source), ("unknown", "fallback"))

    async def test_wrong_source_cannot_substitute(self):
        self.respond(finding(spans=["S2.P1"]), finding("B2", spans=["S2.P1"]))
        answer = grounded_answer(
            "Expires in 30 days. [S1]\nExpires in 30 days. [S2]",
            (source("S1", "The policy applies to guests."),
             source("S2", "Contractor access expires after 30 days.")),
        )
        result = await self.verifier.verify(answer)
        self.assertEqual(result.status, "unknown")
        self.assertEqual(result.findings[0].verdict, "uncertain")

    async def test_supported_but_without_evidence_is_unknown(self):
        self.respond(finding(spans=[]))
        result = await self.verifier.verify(grounded_answer())
        self.assertEqual(result.status, "unknown")

    async def test_cited_blocks_cannot_be_ignored(self):
        self.respond(finding(verdict="non_factual", spans=[]))
        result = await self.verifier.verify(grounded_answer())
        self.assertEqual(result.status, "unknown")

    async def test_uncited_factual_block_is_unknown(self):
        self.respond(finding(), finding("B2"))
        result = await self.verifier.verify(
            grounded_answer("Contractor access expires after 30 days. [S1]\n"
                            "The expiry period is 30 days.")
        )
        self.assertEqual(result.status, "unknown")

    async def test_grouped_citations_require_all_sources(self):
        answer = grounded_answer(
            "Expiry is 30 days. [S1, S2]", (source(), source("S2"))
        )
        self.respond(finding(spans=["S1.P1"]))
        self.assertEqual((await self.verifier.verify(answer)).status, "unknown")
        self.respond(finding(spans=["S1.P1", "S2.P1"]))
        self.assertEqual((await self.verifier.verify(answer)).status, "verified")

    async def test_citation_integrity_checked_before_llm(self):
        answer = grounded_answer("Expiry is 30 days. [S99]")
        result = await self.verifier.verify(answer)
        self.assertEqual((result.status, result.source), ("unsupported", "citation_validation"))
        self.provider.generate_structured.assert_not_called()

    async def test_skip_no_context_answer(self):
        answer = replace(grounded_answer(), grounded=False, citations=(), sources=())
        result = await self.verifier.verify(answer)
        self.assertEqual(result.status, "skipped")
        self.provider.generate_structured.assert_not_called()

    async def test_no_truncation_when_over_budget(self):
        verifier = AnswerVerifier(llm_provider=self.provider, max_input_characters=1)
        result = await verifier.verify(grounded_answer())
        self.assertEqual((result.status, result.source), ("unknown", "context_limit"))
        self.provider.generate_structured.assert_not_called()

    async def test_block_limit(self):
        verifier = AnswerVerifier(llm_provider=self.provider, max_blocks=1)
        result = await verifier.verify(grounded_answer("Title\nExpiry is 30 days. [S1]"))
        self.assertEqual(result.source, "context_limit")
        self.provider.generate_structured.assert_not_called()

    async def test_malformed_and_provider_failure_are_unknown(self):
        for response in ["invalid-json", '{"findings":[]}', '{"findings":[{}]}']:
            self.provider.generate_structured.return_value = response
            result = await self.verifier.verify(grounded_answer())
            self.assertEqual((result.status, result.source), ("unknown", "fallback"))
        for error in [LLMProviderError(), RuntimeError("provider failure")]:
            self.provider.generate_structured.side_effect = error
            result = await self.verifier.verify(grounded_answer())
            self.assertEqual((result.status, result.source), ("unknown", "fallback"))

    async def test_prompt_uses_only_answer_and_exact_cited_excerpt(self):
        self.respond(finding())
        answer = grounded_answer(sources=(source(content="Exact excerpt."),))
        await self.verifier.verify(answer)
        payload = json.loads(self.provider.generate_structured.call_args.kwargs["user_prompt"])
        self.assertEqual(payload["question"], answer.query)
        self.assertEqual(payload["answer_blocks"][0]["text"], answer.answer)
        self.assertEqual(payload["sources"][0]["spans"], [
            {"id": "S1.P1", "text": "Exact excerpt."}
        ])

    def test_invalid_configuration(self):
        for kwargs in [{"max_blocks": 0}, {"max_blocks": 33}, {"max_input_characters": 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AnswerVerifier(llm_provider=self.provider, **kwargs)


if __name__ == "__main__":
    unittest.main()
