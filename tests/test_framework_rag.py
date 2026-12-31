"""Contracts introduced by the framework-first refactor (no network/API keys)."""
import json
from datetime import UTC, datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from backend.app.core.config import settings
from backend.app.llms.chains import structured_chain
from backend.app.services import rag_tracing


class Output(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    value: int


@pytest.mark.asyncio
async def test_native_chain_preserves_prompt_and_schema():
    provider = Mock()
    provider.generate_structured.return_value = '{"value": 42}'
    chain = structured_chain(provider, 'JSON {"value": 42}', Output, "test_schema")
    result = await chain.ainvoke({"user_prompt": 'Text containing {literal} braces'})
    assert result == Output(value=42)
    provider.generate_structured.assert_called_once_with(
        system_prompt='JSON {"value": 42}', user_prompt='Text containing {literal} braces',
        schema_name="test_schema", schema=Output.model_json_schema(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ['{"value":42', 'prose {"value":42}', '{"value":"42"}',
                                '{"value":42,"extra":true}', '```json\n{"value":42}\n```'])
async def test_parser_rejects_invalid_instead_of_repairing(raw):
    provider = Mock()
    provider.generate_structured.return_value = raw
    chain = structured_chain(provider, "system", Output, "strict")
    with pytest.raises(ValidationError):
        await chain.ainvoke({"user_prompt": "question"})
    provider.generate_structured.assert_called_once()


@pytest.mark.asyncio
async def test_json_text_mode_keeps_router_transport():
    provider = Mock()
    provider.generate.return_value = '{"value":42}'
    chain = structured_chain(provider, "system", Output, "router", native=False)
    assert await chain.ainvoke({"user_prompt": "question"}) == Output(value=42)
    provider.generate.assert_called_once_with(system_prompt="system", user_prompt="question")
    provider.generate_structured.assert_not_called()


@pytest.mark.asyncio
async def test_opt_in_trace_exports_only_metadata(monkeypatch):
    monkeypatch.setattr(settings, "rag_langsmith_enabled", True)
    monkeypatch.setattr(settings, "langsmith_api_key", SecretStr("test-only"))
    publish = Mock()
    monkeypatch.setattr(rag_tracing, "_publish", publish)

    async with rag_tracing.rag_trace():
        chain = RunnableLambda(lambda value: value, name="private_step")
        assert await chain.ainvoke("SECRET_SOURCE_CONTENT") == "SECRET_SOURCE_CONTENT"

    publish.assert_called_once()
    rows = publish.call_args.args[0]
    assert rows and rows[0]["name"] == "private_step"
    assert all(row["inputs"] == row["outputs"] == {} for row in rows)
    assert "SECRET_SOURCE_CONTENT" not in json.dumps(rows, default=str)


@pytest.mark.asyncio
async def test_disabled_trace_never_exports(monkeypatch):
    monkeypatch.setattr(settings, "rag_langsmith_enabled", False)
    publish = Mock()
    monkeypatch.setattr(rag_tracing, "_publish", publish)
    async with rag_tracing.rag_trace():
        await RunnableLambda(lambda value: value).ainvoke("private")
    publish.assert_not_called()


def test_export_redacts_exception_and_preserves_hierarchy():
    run_id = uuid4()
    run = SimpleNamespace(
        id=run_id, trace_id=run_id, parent_run_id=None, dotted_order="order",
        name="generate", run_type="chain", start_time=datetime.now(UTC),
        end_time=datetime.now(UTC), error="sensitive exception details",
        child_runs=[], inputs={"private": "first"}, outputs={"private": "second"},
    )
    row, = rag_tracing._trace_rows([run])
    assert row["error"] == "step_failed"
    assert row["inputs"] == row["outputs"] == {}
    assert row["trace_id"] == run_id
    assert "sensitive" not in str(row)
