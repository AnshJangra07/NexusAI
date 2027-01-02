"""Opt-in metadata-only tracing for both RAG workflows."""
import asyncio
from contextlib import asynccontextmanager
from functools import lru_cache
from time import time_ns

from langchain_core.tracers.context import collect_runs
from langsmith import Client, tracing_context

from backend.app.core import langfuse_tracing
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
async def rag_trace(workflow: str | None = None):
    # Disable automatic payload tracing, even when LANGSMITH_TRACING is set;
    # this workflow exports explicit metadata only after an opt-in.
    with tracing_context(enabled=False):
        langsmith_enabled = bool(settings.rag_langsmith_enabled and settings.langsmith_api_key)
        langfuse_enabled = langfuse_tracing.enabled()
        config = {"run_name": workflow} if workflow else {}
        if not (langsmith_enabled or langfuse_enabled):
            yield config
            return
        with (
            collect_runs() as collector,
            langfuse_tracing.capture_groq_calls(langfuse_enabled) as calls,
        ):
            # Explicit callbacks retain the graph root and node runs even when
            # implicit callback contexts do not propagate across async tasks.
            if workflow:
                config["callbacks"] = [collector]
            start = time_ns()
            failed = False
            try:
                yield config
            except BaseException:
                failed = True
                raise
            finally:
                end = max(start, time_ns())
                try:
                    rows = list(_trace_rows(collector.traced_runs))
                    if langsmith_enabled:
                        await asyncio.to_thread(
                            _publish, rows, settings.langsmith_api_key.get_secret_value(),
                            settings.rag_langsmith_project,
                        )
                    if langfuse_enabled:
                        if workflow:
                            await asyncio.to_thread(
                                langfuse_tracing.publish, rows, calls,
                                workflow={
                                    "name": workflow, "start_ns": start,
                                    "end_ns": end, "error": failed,
                                },
                            )
                        else:
                            await asyncio.to_thread(langfuse_tracing.publish, rows, calls)
                except Exception as exc:
                    logger.warning("rag_trace_failed", error_type=type(exc).__name__)
