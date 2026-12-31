"""Opt-in, metadata-only LangSmith traces; never export source text or prompts."""
import asyncio
from contextlib import asynccontextmanager
from functools import lru_cache

from langchain_core.tracers.context import collect_runs
from langsmith import Client, tracing_context

from backend.app.core.config import settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _client(api_key: str) -> Client:
    return Client(api_key=api_key, hide_inputs=True, hide_outputs=True, hide_metadata=True)


def _trace_rows(runs):
    # Pick only framework-owned identifiers, names, times and success/failure.
    # Do not serialize Run objects wholesale (they contain enterprise documents).
    for run in runs:
        yield {
            "id": run.id, "name": run.name, "run_type": run.run_type,
            "trace_id": run.trace_id, "parent_run_id": run.parent_run_id,
            "dotted_order": run.dotted_order, "start_time": run.start_time,
            "end_time": run.end_time, "inputs": {}, "outputs": {},
            "error": "step_failed" if run.error else None,
        }
        yield from _trace_rows(run.child_runs)


def _publish(rows, api_key: str, project: str) -> None:
    try:
        client = _client(api_key)
        for row in rows:
            client.create_run(project_name=project, **row)
    except Exception as exc:
        # Observability is diagnostic: failure must never break RAG.
        logger.warning("rag_trace_export_failed", error_type=type(exc).__name__)


@asynccontextmanager
async def rag_trace():
    # Disable automatic payload tracing, even when LANGSMITH_TRACING is set;
    # this workflow exports explicit metadata only after an opt-in.
    with tracing_context(enabled=False):
        if not settings.rag_langsmith_enabled or not settings.langsmith_api_key:
            yield
            return
        with collect_runs() as collector:
            try:
                yield
            finally:
                try:
                    rows = list(_trace_rows(collector.traced_runs))
                    await asyncio.to_thread(
                        _publish, rows, settings.langsmith_api_key.get_secret_value(),
                        settings.rag_langsmith_project,
                    )
                except Exception as exc:
                    logger.warning("rag_trace_failed", error_type=type(exc).__name__)
