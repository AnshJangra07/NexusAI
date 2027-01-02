"""Verify that the observability path neither exports payloads nor changes RAG."""
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from backend.app.core.config import settings
from backend.app.core import langfuse_tracing as lf
from backend.app.services import rag_tracing


def enable(monkeypatch):
    monkeypatch.setattr(settings, "rag_langfuse_enabled", True)
    monkeypatch.setattr(settings, "langfuse_public_key", SecretStr("test-public"))
    monkeypatch.setattr(settings, "langfuse_secret_key", SecretStr("test-secret"))
    monkeypatch.setattr(settings, "rag_langsmith_enabled", False)


def test_metadata_only_groq_capture():
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=2)),
        choices=["private answer"],
    )
    create = Mock(return_value=response)
    with lf.capture_groq_calls(True) as calls:
        assert lf.trace_groq_call("model", create, model="model", messages=["private"]) is response

        create.side_effect = RuntimeError("private exception")
        with pytest.raises(RuntimeError, match="private exception"):
            lf.trace_groq_call("model", create, model="model", messages=["private"])

    assert len(calls) == 2
    assert calls[0]["usage"] == {"input": 10, "output": 4, "total": 14}
    assert calls[0]["reasoning_tokens"] == 2
    assert calls[1]["error"] and calls[1]["usage"] == {}
    assert "private" not in json.dumps(calls)
    assert all(r["end_ns"] >= r["start_ns"] for r in calls)


@pytest.mark.asyncio
async def test_existing_run_collector_exports_only_metadata(monkeypatch):
    enable(monkeypatch)
    publish = Mock()
    monkeypatch.setattr(lf, "publish", publish)
    def step(value):
        return lf.trace_groq_call(
            "test-model", lambda **kwargs: value, messages=[value],
        )

    async with rag_tracing.rag_trace():
        chain = RunnableLambda(step, name="observability_smoke")
        assert await chain.ainvoke("private source text") == "private source text"
    rows, calls = publish.call_args.args
    assert rows[0]["name"] == "observability_smoke"
    assert rows[0]["inputs"] == rows[0]["outputs"] == {}
    assert len(calls) == 1
    assert "private source text" not in json.dumps([rows, calls], default=str)


@pytest.mark.asyncio
async def test_langfuse_disabled_no_export(monkeypatch):
    monkeypatch.setattr(settings, "rag_langfuse_enabled", False)
    monkeypatch.setattr(settings, "rag_langsmith_enabled", False)
    publish = Mock()
    monkeypatch.setattr(lf, "publish", publish)
    async with rag_tracing.rag_trace():
        await RunnableLambda(lambda x: x).ainvoke("private")
    publish.assert_not_called()


def test_missing_credentials(monkeypatch):
    enable(monkeypatch)
    monkeypatch.setattr(settings, "langfuse_secret_key", None)
    assert not lf.enabled()


def test_export_failure_is_nonfatal(monkeypatch):
    monkeypatch.setattr(lf, "_client", Mock(side_effect=RuntimeError("private")))
    lf.publish([], [])


def test_emit_preserves_timing_tree_and_numeric_usage():
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    start = datetime.now(UTC)
    root_id, child_id = uuid4(), uuid4()
    rows = [
        dict(id=root_id, parent_run_id=None, name="classic_rag", start_time=start,
             end_time=start + timedelta(seconds=2), error=None),
        dict(id=child_id, parent_run_id=root_id, name="retrieve", start_time=start,
             end_time=start + timedelta(seconds=1), error=None),
    ]
    ns = int(start.timestamp() * 1e9)
    calls = [dict(model="model", start_ns=ns, end_ns=ns + 123,
                  usage={"input": 10, "output": 4, "total": 14}, error=True)]
    try:
        lf._emit(provider.get_tracer(lf.SCOPE), rows, calls)
        root, retrieval, generation = exporter.get_finished_spans()
        assert retrieval.parent.span_id == generation.parent.span_id == root.context.span_id
        assert root.context.trace_id == retrieval.context.trace_id == generation.context.trace_id
        assert retrieval.end_time - retrieval.start_time == pytest.approx(1e9, abs=1024)
        assert generation.end_time - generation.start_time == 123
        assert generation.status.description == "step_failed"
        assert json.loads(generation.attributes["langfuse.observation.usage_details"]) == calls[0]["usage"]
    finally:
        provider.shutdown()


@pytest.mark.asyncio
async def test_named_graph_captures_root_and_nodes(monkeypatch):
    from typing import TypedDict
    from langgraph.graph import StateGraph, START, END

    enable(monkeypatch)
    publish = Mock()
    monkeypatch.setattr(lf, "publish", publish)

    class State(TypedDict):
        value: str

    graph = StateGraph(State)
    graph.add_node("retrieve", lambda state: {"value": state["value"]})
    graph.add_node("generate", lambda state: {"value": state["value"]})
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    async with rag_tracing.rag_trace("agentic_rag") as config:
        result = await graph.compile().ainvoke({"value": "private document"}, config=config)
    assert result["value"] == "private document"

    rows, calls = publish.call_args.args
    workflow = publish.call_args.kwargs["workflow"]
    assert workflow["name"] == "agentic_rag"
    assert workflow["end_ns"] >= workflow["start_ns"]
    assert not workflow["error"]
    assert {"agentic_rag", "retrieve", "generate"} <= {row["name"] for row in rows}
    assert not calls
    assert "private document" not in json.dumps([rows, calls, workflow], default=str)


@pytest.mark.asyncio
async def test_named_workflow_failure_is_preserved(monkeypatch):
    enable(monkeypatch)
    publish = Mock()
    monkeypatch.setattr(lf, "publish", publish)

    with pytest.raises(RuntimeError, match="private failure"):
        async with rag_tracing.rag_trace("classic_rag"):
            raise RuntimeError("private failure")

    assert publish.call_args.kwargs["workflow"]["error"]
    assert "private failure" not in str(publish.call_args)


def test_emit_keeps_out_of_order_and_orphan_runs():
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    start = datetime.now(UTC)
    ns = int(start.timestamp() * 1e9)
    root_id, retrieve_id = uuid4(), uuid4()

    def row(name, parent, run_id=None):
        return dict(id=run_id or uuid4(), parent_run_id=parent, name=name,
                    start_time=start, end_time=start + timedelta(seconds=1), error=None)

    child = row("query_analysis", retrieve_id)
    rows = [
        child,
        row("generate", uuid4()),  # Missing parent must not hide this node.
        row("retrieve", root_id, retrieve_id),
        row("agentic_rag", None, root_id),
        child,  # Duplicate collected run must appear only once.
    ]
    workflow = dict(name="agentic_rag", start_ns=ns, end_ns=ns + 2_000_000_000,
                    error=False)
    try:
        lf._emit(provider.get_tracer(lf.SCOPE), rows, [], workflow=workflow)
        spans = {span.name: span for span in exporter.get_finished_spans()}
        assert len(exporter.get_finished_spans()) == 4
        root = spans["agentic_rag"]
        assert root.parent is None
        assert root.end_time - root.start_time == 2_000_000_000
        assert spans["retrieve"].parent.span_id == root.context.span_id
        assert spans["generate"].parent.span_id == root.context.span_id
        assert spans["query_analysis"].parent.span_id == spans["retrieve"].context.span_id
        assert all(span.context.trace_id == root.context.trace_id for span in spans.values())
    finally:
        provider.shutdown()


def test_emit_named_root_even_without_collected_runs():
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ns = int(datetime.now(UTC).timestamp() * 1e9)
    workflow = dict(name="classic_rag", start_ns=ns, end_ns=ns + 1000, error=True)
    try:
        lf._emit(provider.get_tracer(lf.SCOPE), [], [], workflow=workflow)
        root, = exporter.get_finished_spans()
        assert root.name == "classic_rag"
        assert root.parent is None
        assert root.status.description == "step_failed"
    finally:
        provider.shutdown()
