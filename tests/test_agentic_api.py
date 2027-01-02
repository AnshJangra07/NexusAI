from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from backend.app.api import routes
from backend.app.api.dependencies import get_llm_provider_dependency
from backend.app.auth import create_access_token
from backend.app.core.config import settings


@pytest.mark.parametrize("workflow", ["classic", "agentic", "adaptive"])
def test_rag_endpoint_workflow_preserves_scope_and_response(
    workflow, client, app, monkeypatch, in_memory_vector_store, fake_embedding_provider
):
    # Explicit flags keep these tests independent of the developer's .env.
    for key, value in {
        "rag_workflow": workflow,
        "rag_generation_max_context_characters": 24_000,
        "rag_agentic_query_routing_enabled": True,
        "rag_agentic_context_optimizer_enabled": True,
        "rag_agentic_context_max_characters": 16_000,
        "rag_agentic_empty_retry_enabled": False,
        "rag_agentic_evidence_checker_enabled": False,
        "rag_agentic_answer_verifier_enabled": True,
        "retrieval_reranking_enabled": False,
    }.items():
        monkeypatch.setattr(settings, key, value)

    in_memory_vector_store.add_documents([
        Document(page_content="Access expires after 30 days.",
                 metadata={"document_id": "doc-1", "chunk_id": "c1"}),
        Document(page_content="Access expires after 90 days.",
                 metadata={"document_id": "doc-2", "chunk_id": "c2"}),
    ])
    store_factory = Mock(return_value=in_memory_vector_store)
    monkeypatch.setattr(routes, "get_vector_store", store_factory)
    provider = Mock()
    provider.generate.return_value = '{"route":"direct"}'
    generated = '{"status":"answered","blocks":[{"text":"Access expires after 30 days.","citations":["S1"]}]}'
    verdict = (
        '{"findings":[{"block_id":"B1","verdict":"unsupported",'
        '"evidence_span_ids":["S1.P1"],"reason":"Deliberate diagnostic verdict."}]}'
    )
    provider.generate_structured.side_effect = (
        [generated, verdict] if workflow == "agentic" else [generated]
    )
    app.dependency_overrides[get_llm_provider_dependency] = lambda: provider

    token = create_access_token(user_id="test-user", organization_id="test-org")
    response = client.post(
        f"{settings.api_prefix}/rag/query",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "knowledge_base_id": "test-kb",
            "query": "When does access expire?",
            "document_id": "doc-1",
            "k": 2,
        },
    )
    assert response.status_code == 200, response.text
    assert response.json() == {
        "query": "When does access expire?",
        "answer": "Access expires after 30 days. [S1]",
        "grounded": True,
        "citations": ["S1"],
        "sources": [{
            "citation_id": "S1", "document_id": "doc-1", "chunk_id": "c1",
            "filename": None, "page_number": None,
        }],
        "retrieved_chunk_count": 1,
    }
    store_factory.assert_called_once_with(
        embedding_provider=fake_embedding_provider,
        organization_id="test-org",
        user_id="test-user",
        knowledge_base_id="test-kb",
    )
    assert in_memory_vector_store.last_document_id == "doc-1"
    assert in_memory_vector_store.last_k == 2
    if workflow == "classic":
        provider.generate.assert_not_called()
        provider.generate_structured.assert_called_once()
    else:
        provider.generate.assert_called_once()
        assert provider.generate_structured.call_count == (2 if workflow == "agentic" else 1)
    for invocation in provider.generate_structured.call_args_list:
        assert "90 days" not in invocation.kwargs["user_prompt"]


@pytest.mark.parametrize("workflow", ["classic", "agentic", "adaptive"])
def test_rag_endpoint_requires_auth_before_store_access(workflow, client, monkeypatch):
    monkeypatch.setattr(settings, "rag_workflow", workflow)
    store_factory = Mock()
    monkeypatch.setattr(routes, "get_vector_store", store_factory)
    response = client.post(
        f"{settings.api_prefix}/rag/query",
        json={"knowledge_base_id": "test-kb", "query": "Test"},
    )
    assert response.status_code == 401, response.text
    store_factory.assert_not_called()
