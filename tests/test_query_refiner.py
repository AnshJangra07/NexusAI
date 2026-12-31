from unittest.mock import Mock

import pytest

from backend.app.agents.query_refiner import QueryRefiner
from backend.app.core.exceptions import LLMProviderError
from backend.app.retrieval import RetrievalResult, RetrievedChunk


def build_retrieval_result() -> RetrievalResult:
    chunk = RetrievedChunk(
        citation_id="S1",
        rank=1,
        content="The policy describes account access.",
        document_id="doc-1",
        chunk_id="chunk-1",
        filename="policy.pdf",
        page_number=1,
        metadata={},
    )
    return RetrievalResult(
        query="When does access expire?",
        chunks=(chunk,),
        context="[S1]\nThe policy describes account access.",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response, expected_query, expected_source",
    [
        (
            '{"search_query": "  account access expiration policy "}',
            "account access expiration policy",
            "llm",
        ),
        (
            '{"search_query": " WHEN does access expire? "}',
            None,
            "no_rewrite",
        ),
        (
            '{"search_query": ""}',
            None,
            "no_rewrite",
        ),
        (
            "Invalid JSON",
            None,
            "fallback",
        ),
    ],
)
async def test_query_refinement(
    response: str,
    expected_query: str | None,
    expected_source: str,
) -> None:
    provider = Mock()
    provider.generate_structured.return_value = response
    refiner = QueryRefiner(llm_provider=provider)

    refinement = await refiner.refine(build_retrieval_result())

    assert refinement.query == expected_query
    assert refinement.source == expected_source
    provider.generate_structured.assert_called_once()


@pytest.mark.asyncio
async def test_query_refinement_falls_back_on_provider_error() -> None:
    provider = Mock()
    provider.generate_structured.side_effect = LLMProviderError()
    refiner = QueryRefiner(llm_provider=provider)

    refinement = await refiner.refine(build_retrieval_result())

    assert refinement.query is None
    assert refinement.source == "fallback"


@pytest.mark.asyncio
async def test_query_refinement_respects_context_limit() -> None:
    provider = Mock()
    refiner = QueryRefiner(
        llm_provider=provider,
        max_input_characters=1,
    )

    refinement = await refiner.refine(build_retrieval_result())

    assert refinement.query is None
    assert refinement.source == "context_limit"
    provider.generate_structured.assert_not_called()
