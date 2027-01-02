from unittest.mock import Mock, call

import pytest
from langchain_core.documents import Document

from backend.app.agents import AgenticRAGService
from backend.app.agents.evidence_checker import EvidenceChecker
from backend.app.retrieval import RetrievalResult, RetrievedChunk
from backend.app.agents.graph import build_rag_graph
from backend.app.agents.query_analyzer import QueryAnalyzer
from backend.app.agents.query_decomposer import QueryDecomposer
from backend.app.agents.query_refiner import QueryRefiner
from backend.app.core.exceptions import (
    InvalidQueryError,
    LLMProviderError,
)
from backend.app.generation import GroundedAnswerService
from backend.app.retrieval import RetrievalService
from backend.app.services.rag_query import RAGQueryService


def build_services(documents):

    vector_store = Mock()

    vector_store.similarity_search.return_value = documents

    llm_provider = Mock()

    llm_provider.generate_structured.return_value = (
        '{"status":"answered","blocks":[{"text":"Contractor access expires after 30 days.","citations":["S1"]}]}'
    )

    retrieval_service = RetrievalService(
        vector_store=vector_store,
    )

    generation_service = GroundedAnswerService(
        llm_provider=llm_provider,
    )

    return (
        retrieval_service,
        generation_service,
        vector_store,
        llm_provider,
    )


@pytest.mark.asyncio
async def test_agentic_matches_existing_rag():

    documents = [
        Document(
            page_content=(
                "Contractor access expires after 30 days."
            ),
            metadata={
                "document_id": "doc-1",
                "chunk_id": "chunk-1",
            },
        )
    ]

    retrieval, generation, store, _ = build_services(
        documents
    )

    existing = RAGQueryService(
        retrieval_service=retrieval,
        generation_service=generation,
    )

    agentic = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
    )

    kwargs = {
        "query": "When does contractor access expire?",
        "k": 5,
        "document_id": "doc-1",
    }

    expected = await existing.answer(**kwargs)
    actual = await agentic.answer(**kwargs)

    assert actual == expected

    store.similarity_search.assert_called_with(
        kwargs["query"],
        k=5,
        document_id="doc-1",
    )

    assert actual.grounded is True
    assert actual.citations == ("S1",)


@pytest.mark.asyncio
async def test_agentic_handles_empty_context():

    retrieval, generation, _, llm = build_services([])

    agentic = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
    )

    result = await agentic.answer(
        query="Unknown information",
    )

    assert result.grounded is False
    assert result.retrieved_chunk_count == 0
    assert result.citations == ()

    llm.generate_structured.assert_not_called()


@pytest.mark.asyncio
async def test_agentic_rejects_invalid_query():

    retrieval, generation, store, _ = build_services([])

    agentic = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
    )

    with pytest.raises(InvalidQueryError):
        await agentic.answer(query="   ")

    store.similarity_search.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response, expected_route, expected_source",
    [
        ('{"route": "direct"}', "direct", "llm"),
        ('{"route": "complex"}', "complex", "llm"),
        ('{"route": "unknown"}', "direct", "fallback"),
        ("Invalid JSON", "direct", "fallback"),
        (LLMProviderError(), "direct", "fallback"),
    ],
)
async def test_query_routing(
    response,
    expected_route,
    expected_source,
):
    retrieval, generation, _, _ = build_services([])
    classifier = Mock()
    if isinstance(response, Exception):
        classifier.generate.side_effect = response
    else:
        classifier.generate.return_value = response
    agent = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
        query_analyzer=QueryAnalyzer(
            llm_provider=classifier,
        ),
    )

    result = await agent.graph.ainvoke(
        {
            "query": "A valid question",
            "k": 5,
            "document_id": None,
        }
    )

    assert result["query_analysis"].route == expected_route
    assert result["query_analysis"].source == expected_source


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response, expected_queries, expected_source",
    [
        (
            '{"subqueries": ["Hosted security", "Private security"]}',
            (
                "Compare deployments",
                "Hosted security",
                "Private security",
            ),
            "llm",
        ),
        (
            '{"subqueries": []}',
            ("Compare deployments",),
            "fallback",
        ),
        (
            '{"unexpected": []}',
            ("Compare deployments",),
            "fallback",
        ),
        (
            '{"subqueries": ["Compare deployments"]}',
            ("Compare deployments",),
            "fallback",
        ),
        (
            '{"subqueries": ["A", "B", "C"]}',
            ("Compare deployments",),
            "fallback",
        ),
        (
            "Invalid JSON",
            ("Compare deployments",),
            "fallback",
        ),
        (
            LLMProviderError(),
            ("Compare deployments",),
            "fallback",
        ),
    ],
)
async def test_query_decomposition(
    response,
    expected_queries,
    expected_source,
):
    provider = Mock()
    if isinstance(response, Exception):
        provider.generate.side_effect = response
    else:
        provider.generate.return_value = response
    decomposer = QueryDecomposer(
        llm_provider=provider,
    )

    plan = await decomposer.decompose(
        "Compare deployments"
    )

    assert plan.queries == expected_queries
    assert plan.source == expected_source
    provider.generate.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route",
    ["direct", "complex"],
)
async def test_conditional_decomposition(route):
    retrieval, generation, store, _ = build_services([])
    classifier = Mock()
    classifier.generate.return_value = (
        f'{{"route": "{route}"}}'
    )
    planner = Mock()
    planner.generate.return_value = (
        '{"subqueries": ["Hosted security", "Private security"]}'
    )
    agent = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
        query_analyzer=QueryAnalyzer(
            llm_provider=classifier,
        ),
        query_decomposer=QueryDecomposer(
            llm_provider=planner,
        ),
    )

    state = await agent.graph.ainvoke(
        {
            "query": "Compare deployments",
            "k": 5,
            "document_id": "doc-1",
        }
    )

    if route == "complex":
        planner.generate.assert_called_once()
        assert store.similarity_search.call_args_list == [
            call("Compare deployments", k=5, document_id="doc-1"),
            call("Hosted security", k=5, document_id="doc-1"),
            call("Private security", k=5, document_id="doc-1"),
        ]
    else:
        planner.generate.assert_not_called()
        store.similarity_search.assert_called_once_with(
            "Compare deployments",
            k=5,
            document_id="doc-1",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query, k",
    [
        ("   ", 5),
        ("Valid question", 0),
    ],
)
async def test_validation_before_query_analysis(query, k):
    retrieval, generation, store, _ = build_services([])
    classifier = Mock()
    agent = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
        query_analyzer=QueryAnalyzer(
            llm_provider=classifier,
        ),
    )

    with pytest.raises(InvalidQueryError):
        await agent.answer(query=query, k=k)

    classifier.generate.assert_not_called()
    store.similarity_search.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response, expected_status, expected_source",
    [
        (
            '{"scope_complete":true,"requirements":['
            '{"requirement":"Contractor access expiry",'
            '"candidate_answer":"30 days","verdict":"supported",'
            '"evidence_span_ids":["S1.P1"],"scope_verdict":"matched",'
            '"scope_span_ids":["S1.P1"]}]}',
            "sufficient",
            "llm",
        ),
        (
            '{"scope_complete":true,"requirements":['
            '{"requirement":"Hosted access policy",'
            '"candidate_answer":"30 days","verdict":"supported",'
            '"evidence_span_ids":["S1.P1"],"scope_verdict":"matched",'
            '"scope_span_ids":["S1.P1"]},'
            '{"requirement":"Private access policy","verdict":"missing",'
            '"candidate_answer":"","evidence_span_ids":[],'
            '"scope_verdict":"missing","scope_span_ids":[]}]}',
            "insufficient",
            "llm",
        ),
        (
            '{"scope_complete":true,"requirements":['
            '{"requirement":"Contractor access expiry",'
            '"candidate_answer":"30 days","verdict":"supported",'
            '"evidence_span_ids":["S99.P1"],"scope_verdict":"matched",'
            '"scope_span_ids":["S1.P1"]}]}',
            "unknown",
            "fallback",
        ),
        (
            '{"scope_complete":true,"requirements":['
            '{"requirement":"Contractor access expiry",'
            '"candidate_answer":"","verdict":"supported",'
            '"evidence_span_ids":[],"scope_verdict":"matched",'
            '"scope_span_ids":["S1.P1"]}]}',
            "unknown",
            "fallback",
        ),
        (
            '{"scope_complete":true,"requirements":['
            '{"requirement":"Contractor access expiry",'
            '"candidate_answer":"30 days","verdict":"supported",'
            '"evidence_span_ids":["S1.P99"],"scope_verdict":"matched",'
            '"scope_span_ids":["S1.P1"]}]}',
            "unknown",
            "fallback",
        ),
        (
            '{"scope_complete":false,"requirements":['
            '{"requirement":"Contractor access expiry",'
            '"candidate_answer":"30 days","verdict":"supported",'
            '"evidence_span_ids":["S1.P1"],"scope_verdict":"matched",'
            '"scope_span_ids":["S1.P1"]}]}',
            "unknown",
            "llm",
        ),
        (
            '{"scope_complete":true,"requirements":['
            '{"requirement":"Contractor access expiry",'
            '"candidate_answer":"30 days","verdict":"supported",'
            '"evidence_span_ids":["S1.P1"],"scope_verdict":"missing",'
            '"scope_span_ids":[]}]}',
            "insufficient",
            "llm",
        ),
        (
            "Invalid JSON",
            "unknown",
            "fallback",
        ),
        (
            LLMProviderError(),
            "unknown",
            "fallback",
        ),
    ],
)
async def test_evidence_assessment(
    response,
    expected_status,
    expected_source,
):
    documents = [
        Document(
            page_content="Contractor access expires after 30 days.",
            metadata={
                "document_id": "doc-1",
                "chunk_id": "chunk-1",
            },
        )
    ]
    retrieval, _, _, _ = build_services(documents)
    result = await retrieval.retrieve(
        query="When does contractor access expire?",
        k=5,
        document_id="doc-1",
    )
    provider = Mock()
    if isinstance(response, Exception):
        provider.generate_structured.side_effect = response
    else:
        provider.generate_structured.return_value = response
    checker = EvidenceChecker(
        llm_provider=provider,
    )

    assessment = await checker.assess(result)

    assert assessment.status == expected_status
    assert assessment.source == expected_source
    provider.generate_structured.assert_called_once()


@pytest.mark.asyncio
async def test_evidence_scope_from_unrelated_document_is_uncertain():
    retrieval_result = RetrievalResult(
        query="When does contractor access expire?",
        chunks=(
            RetrievedChunk(
                citation_id="S1",
                rank=1,
                content="Contractor access expires after 30 days.",
                document_id="policy-a",
                chunk_id="chunk-a",
                filename="policy-a.pdf",
                page_number=None,
                metadata={},
            ),
            RetrievedChunk(
                citation_id="S2",
                rank=2,
                content="This policy applies to contractor access.",
                document_id="policy-b",
                chunk_id="chunk-b",
                filename="policy-b.pdf",
                page_number=None,
                metadata={},
            ),
        ),
        context="",
    )
    provider = Mock()
    provider.generate_structured.return_value = (
        '{"scope_complete":true,"requirements":['
        '{"requirement":"Contractor access expiry",'
        '"candidate_answer":"30 days","verdict":"supported",'
        '"evidence_span_ids":["S1.P1"],"scope_verdict":"matched",'
        '"scope_span_ids":["S2.P1"]}]}'
    )
    checker = EvidenceChecker(llm_provider=provider)

    assessment = await checker.assess(retrieval_result)

    assert assessment.status == "unknown"
    assert assessment.requirements[0]["verdict"] == "uncertain"


@pytest.mark.asyncio
async def test_evidence_checker_empty_context():
    retrieval, _, _, _ = build_services([])
    result = await retrieval.retrieve(
        query="Unknown information"
    )
    provider = Mock()
    checker = EvidenceChecker(
        llm_provider=provider,
    )

    assessment = await checker.assess(result)

    assert assessment.status == "insufficient"
    assert assessment.source == "empty_context"
    provider.generate_structured.assert_not_called()


@pytest.mark.asyncio
async def test_evidence_assessment_in_graph():
    documents = [
        Document(
            page_content="Contractor access expires after 30 days.",
            metadata={
                "document_id": "doc-1",
                "chunk_id": "chunk-1",
            },
        )
    ]
    retrieval, _, _, _ = build_services(documents)
    provider = Mock()
    provider.generate_structured.return_value = (
        '{"scope_complete":true,"requirements":['
        '{"requirement":"Contractor access expiry",'
        '"candidate_answer":"30 days","verdict":"supported",'
        '"evidence_span_ids":["S1.P1"],"scope_verdict":"matched",'
        '"scope_span_ids":["S1.P1"]}]}'
    )
    graph = build_rag_graph(
        retrieval_service=retrieval,
        generation_service=None,
        evidence_checker=EvidenceChecker(
            llm_provider=provider,
        ),
    )

    state = await graph.ainvoke(
        {
            "query": "When does contractor access expire?",
            "k": 5,
            "document_id": "doc-1",
        }
    )

    assert state["evidence_assessment"].status == "sufficient"
    assert state["evidence_assessment"].source == "llm"
    provider.generate_structured.assert_called_once()


@pytest.mark.asyncio
async def test_adaptive_retrieval_recovers_context():
    retrieval, _, store, _ = build_services([])

    document = Document(
        page_content="Contractor access expires after 30 days.",
        metadata={
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
        },
    )
    store.similarity_search.side_effect = [
        [],
        [],
        [document],
    ]

    provider = Mock()
    provider.generate_structured.return_value = (
        '{"search_query":"Contractor access expiry policy"}'
    )

    graph = build_rag_graph(
        retrieval_service=retrieval,
        generation_service=None,
        query_refiner=QueryRefiner(
            llm_provider=provider,
        ),
    )

    state = await graph.ainvoke(
        {
            "query": "When does contractor access expire?",
            "k": 5,
            "document_id": "doc-1",
        }
    )

    assert state["retry_attempts"] == 1
    assert state["retry_status"] == "recovered"
    assert state["retrieval_result"].has_context
    assert len(state["retrieval_result"].chunks) == 1

    provider.generate_structured.assert_called_once()
    assert store.similarity_search.call_count == 3


@pytest.mark.asyncio
async def test_adaptive_retrieval_skips_existing_context():
    document = Document(
        page_content="Contractor access expires after 30 days.",
        metadata={
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
        },
    )
    retrieval, _, store, _ = build_services([document])
    provider = Mock()

    graph = build_rag_graph(
        retrieval_service=retrieval,
        generation_service=None,
        query_refiner=QueryRefiner(
            llm_provider=provider,
        ),
    )

    state = await graph.ainvoke(
        {
            "query": "When does contractor access expire?",
            "k": 5,
            "document_id": "doc-1",
        }
    )

    assert state["retry_attempts"] == 0
    assert state["retry_status"] == "not_needed"

    provider.generate_structured.assert_not_called()
    store.similarity_search.assert_called_once()


@pytest.mark.asyncio
async def test_adaptive_retrieval_stops_after_one_retry():
    retrieval, _, store, _ = build_services([])
    provider = Mock()
    provider.generate_structured.return_value = (
        '{"search_query":"Alternative policy search"}'
    )

    graph = build_rag_graph(
        retrieval_service=retrieval,
        generation_service=None,
        query_refiner=QueryRefiner(
            llm_provider=provider,
        ),
    )

    state = await graph.ainvoke(
        {
            "query": "Unknown information",
            "k": 5,
            "document_id": None,
        }
    )

    assert state["retry_attempts"] == 1
    assert state["retry_status"] == "still_empty"
    assert not state["retrieval_result"].has_context

    provider.generate_structured.assert_called_once()
    assert store.similarity_search.call_count == 3


# uv run --no-sync python -m pytest tests/test_agentic_rag.py -v