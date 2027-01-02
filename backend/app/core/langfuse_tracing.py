"""Private, metadata-only Langfuse exporter for existing LangChain run trees."""
import asyncio
import json
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from threading import Lock
from time import time_ns

from backend.app.core.config import settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)
SCOPE = "nexusai.rag"
# Only code-defined names are exported, never dynamically supplied run names.
STEP_NAMES = {
    "classic_rag", "agentic_rag", "adaptive_rag", "observability_smoke", "analyze",
    "plan_retrieval", "retrieve", "retry_retrieval", "optimize_context",
    "assess_evidence", "generate", "verify_answer", "query_analysis",
    "query_decomposition", "query_refinement", "evidence_assessment",
    "answer_verification", "grounded_answer", "ChatPromptTemplate",
    "StrictPydanticParser", "RunnableSequence",
}
STEP_NAMES |= {name + "_model" for name in STEP_NAMES}
_calls = ContextVar("nexusai_groq_calls", default=None)
_client_lock = Lock()


def enabled() -> bool:
    if not settings.rag_langfuse_enabled:
        return False
    if not (settings.langfuse_public_key and settings.langfuse_secret_key
            and settings.langfuse_public_key.get_secret_value().strip()
            and settings.langfuse_secret_key.get_secret_value().strip()):
        logger.warning("langfuse_credentials_missing")
        return False
    return True


@contextmanager
def capture_groq_calls(active: bool):
    rows = []
    token = _calls.set(rows if active else None)
    try:
        yield rows
    finally:
        _calls.reset(token)


def trace_groq_call(model_name: str, create, **kwargs):
    """Observe one actual HTTP attempt without intercepting its result or error."""
    rows = _calls.get()
    if rows is None:
        return create(**kwargs)
    start = time_ns()
    record = {"model": model_name, "start_ns": start, "usage": {}, "error": False}
    try:
        response = create(**kwargs)
    except BaseException:
        record["error"] = True
        raise
    else:
        # Only actual reported numeric usage; never estimate missing tokens.
        try:
            usage = getattr(response, "usage", None)
            for key, field in (("input", "prompt_tokens"), ("output", "completion_tokens"),
                               ("total", "total_tokens")):
                value = getattr(usage, field, None)
                if type(value) is int and value >= 0:
                    record["usage"][key] = value
            details = getattr(usage, "completion_tokens_details", None)
            reasoning = getattr(details, "reasoning_tokens", None)
            if type(reasoning) is int and reasoning >= 0:
                # Reasoning is a subset of output, not additional billable usage.
                record["reasoning_tokens"] = reasoning
        except Exception as exc:
            logger.warning("groq_usage_trace_failed", error_type=type(exc).__name__)
        return response
    finally:
        record["end_ns"] = max(start, time_ns())
        rows.append(record)


@lru_cache(maxsize=1)
def _client():
    # Lazy optional SDK. A private OTel provider isolates our allowlisted spans
    # from ambient HTTP/DB instrumentation and any unrelated trace exporter.
    from langfuse import Langfuse
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider(resource=Resource({"service.name": "nexusai"}))
    client = Langfuse(
        public_key=settings.langfuse_public_key.get_secret_value(),
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        environment=settings.app_environment,
        timeout=5,
        tracer_provider=provider,
        should_export_span=lambda span: (
            span.instrumentation_scope is not None
            and span.instrumentation_scope.name == SCOPE
        ),
    )
    return client, provider.get_tracer(SCOPE)


def _emit(tracer, rows, calls, *, workflow=None):
    from opentelemetry.context import Context
    from opentelemetry.trace import Status, StatusCode, set_span_in_context

    # Collected runs can arrive in completion order, including duplicate
    # entries and nested chains whose original parent was not collected.
    by_id = {
        row["id"]: row for row in rows
        if row["start_time"] is not None and row["end_time"] is not None
    }
    roots = [row for row in by_id.values() if row["parent_run_id"] not in by_id]
    roots.sort(key=lambda row: row["start_time"])
    if workflow is not None:
        root = next((row for row in roots if row["name"] == workflow["name"]), None)
    elif roots:
        root = roots[0]
        workflow = {
            "name": root["name"],
            "start_ns": int(root["start_time"].timestamp() * 1e9),
            "end_ns": int(root["end_time"].timestamp() * 1e9),
            "error": bool(root["error"]),
        }
    else:
        return
    trace_name = workflow["name"] if workflow["name"] in STEP_NAMES else "rag_workflow"
    shared = {"langfuse.trace.name": trace_name, "langfuse.trace.public": False}
    spans = {}

    def emit(name, parent, start, end, error, attributes):
        context = set_span_in_context(parent, Context()) if parent else Context()
        span = tracer.start_span(
            name, context=context, start_time=start,
            attributes={**shared, **attributes},
        )
        if error:
            span.set_status(Status(StatusCode.ERROR, "step_failed"))
        span.end(end_time=max(start, end))
        return span

    parent = emit(
        trace_name, None, workflow["start_ns"], workflow["end_ns"],
        workflow["error"],
        {"langfuse.observation.type": "agent" if trace_name in {"agentic_rag", "adaptive_rag"} else "chain"},
    )
    # Map the framework root to the measured workflow span, preventing duplicates.
    if root is not None:
        spans[root["id"]] = parent

    # Recursively emit parents first regardless of collection order. Orphaned
    # runs stay visible under the workflow, without inventing node relationships.
    visiting = set()

    def emit_row(run_id):
        if run_id in spans:
            return spans[run_id]
        if run_id not in by_id or run_id in visiting:
            return parent
        visiting.add(run_id)
        row = by_id[run_id]
        ancestor = emit_row(row["parent_run_id"])
        name = row["name"] if row["name"] in STEP_NAMES else "framework_step"
        spans[run_id] = emit(
            name, ancestor, int(row["start_time"].timestamp() * 1e9),
            int(row["end_time"].timestamp() * 1e9), bool(row["error"]),
            {"langfuse.observation.type": "retriever" if name == "retrieve" else "chain"},
        )
        visiting.remove(run_id)
        return spans[run_id]

    for run_id in by_id:
        emit_row(run_id)

    # HTTP attempts remain children of the workflow root (not inferred node links).
    for call in calls:
        attributes = {
            "langfuse.observation.type": "generation",
            "langfuse.observation.model.name": call["model"],
            "gen_ai.provider.name": "groq",
        }
        if call["usage"]:
            attributes["langfuse.observation.usage_details"] = json.dumps(call["usage"])
        if "reasoning_tokens" in call:
            attributes["langfuse.observation.metadata.reasoning_tokens"] = str(
                call["reasoning_tokens"]
            )
        emit("groq_request", parent, call["start_ns"], call["end_ns"],
             call["error"], attributes)


def publish(rows, calls, *, workflow=None):
    try:
        with _client_lock:
            _, tracer = _client()
        _emit(tracer, rows, calls, workflow=workflow)
    except Exception as exc:
        logger.warning("langfuse_trace_export_failed", error_type=type(exc).__name__)


async def shutdown():
    """Flush queued traces on graceful API shutdown; never break shutdown."""
    try:
        with _client_lock:
            if not _client.cache_info().currsize:
                return
            client, _ = _client()
            _client.cache_clear()
        await asyncio.to_thread(client.shutdown)
    except Exception as exc:
        logger.warning("langfuse_shutdown_failed", error_type=type(exc).__name__)
