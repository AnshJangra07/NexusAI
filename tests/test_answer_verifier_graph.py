import json
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from backend.app.agents import AgenticRAGService
from backend.app.agents.answer_verifier import AnswerVerifier
from backend.app.agents.context_optimizer import ContextOptimizer
from backend.app.agents.graph import build_rag_graph
from backend.app.generation import GroundedAnswerService
from backend.app.retrieval import RetrievalService


INPUT = {"query": "When does access expire?", "k": 2, "document_id": None}


def services(documents=None, *, generation_limit=24_000):
    store = Mock()
    store.similarity_search.return_value = (
        [Document(page_content="Access expires after 30 days.",
                  metadata={"document_id": "d1", "chunk_id": "c1"})]
        if documents is None else documents
    )
    generation_provider = Mock()
    generation_provider.generate_structured.return_value = '{"status":"answered","blocks":[{"text":"Access expires after 30 days.","citations":["S1"]}]}'
    generation = GroundedAnswerService(
        llm_provider=generation_provider,
        max_context_characters=generation_limit,
    )
    retrieval = RetrievalService(vector_store=store)
    judge = Mock()
    judge.generate_structured.return_value = json.dumps({"findings": [{
        "block_id": "B1", "verdict": "unsupported", "evidence_span_ids": ["S1.P1"],
        "reason": "Deliberate fixture verdict.",
    }]})
    return retrieval, generation, generation_provider, judge


@pytest.mark.asyncio
async def test_opt_in_verifier_does_not_change_answer():
    retrieval, generation, provider, judge = services()
    baseline_graph = build_rag_graph(
        retrieval_service=retrieval, generation_service=generation
    )
    baseline = await baseline_graph.ainvoke(INPUT)
    agent = AgenticRAGService(
        retrieval_service=retrieval,
        generation_service=generation,
        answer_verifier=AnswerVerifier(llm_provider=judge),
    )
    state = await agent.graph.ainvoke(INPUT)
    assert "answer_verification" not in baseline
    assert state["answer_verification"].status == "unsupported"
    assert state["generated_answer"] == baseline["generated_answer"]
    assert provider.generate_structured.call_count == 2
    judge.generate_structured.assert_called_once()


@pytest.mark.asyncio
async def test_empty_context_skips_verifier_provider():
    retrieval, generation, provider, judge = services([])
    graph = build_rag_graph(
        retrieval_service=retrieval,
        generation_service=generation,
        answer_verifier=AnswerVerifier(llm_provider=judge),
    )
    state = await graph.ainvoke(INPUT)
    assert state["answer_verification"].status == "skipped"
    assert not state["generated_answer"].grounded
    provider.generate_structured.assert_not_called()
    judge.generate_structured.assert_not_called()


@pytest.mark.asyncio
async def test_verifier_only_receives_cited_context_after_optimizer():
    docs = [
        Document(page_content="Access expires after 30 days.",
                 metadata={"document_id": "d1", "chunk_id": "c1"}),
        Document(page_content="Never expose this uncited source. " * 80,
                 metadata={"document_id": "d2", "chunk_id": "c2"}),
    ]
    retrieval, generation, provider, judge = services(docs)
    graph = build_rag_graph(
        retrieval_service=retrieval,
        generation_service=generation,
        context_optimizer=ContextOptimizer(max_context_characters=100),
        answer_verifier=AnswerVerifier(llm_provider=judge),
    )
    state = await graph.ainvoke(INPUT)
    payload = json.loads(judge.generate_structured.call_args.kwargs["user_prompt"])
    assert len(state["retrieval_result"].chunks) == 2
    assert len(state["context_optimization"].result.chunks) == 1
    assert [item["citation_id"] for item in payload["sources"]] == ["S1"]
    assert "Never expose" not in json.dumps(payload)
    provider.generate_structured.assert_called_once()


@pytest.mark.asyncio
async def test_verifier_cannot_see_truncated_source_suffix():
    docs = [Document(
        page_content="Access expires after 30 days. " + "padding " * 100 + "SECRET_SUFFIX",
        metadata={"document_id": "d1", "chunk_id": "c1"},
    )]
    retrieval, generation, _, judge = services(docs, generation_limit=100)
    graph = build_rag_graph(
        retrieval_service=retrieval,
        generation_service=generation,
        answer_verifier=AnswerVerifier(llm_provider=judge),
    )
    state = await graph.ainvoke(INPUT)
    assert "SECRET_SUFFIX" in state["retrieval_result"].chunks[0].content
    assert "SECRET_SUFFIX" not in state["generated_answer"].sources[0].content
    assert "SECRET_SUFFIX" not in judge.generate_structured.call_args.kwargs["user_prompt"]


def test_verification_without_generation_rejected():
    retrieval, _, _, judge = services()
    with pytest.raises(ValueError, match="requires a generation service"):
        build_rag_graph(
            retrieval_service=retrieval,
            generation_service=None,
            answer_verifier=AnswerVerifier(llm_provider=judge),
        )
