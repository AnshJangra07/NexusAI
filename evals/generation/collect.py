"""Collect end-to-end production RAG outputs before running any DeepEval judge.

Use the API's RAG factory and the existing read-only benchmark collection.
Every completed question is checkpointed; gold answers never reach the system.
"""
import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path
from statistics import mean
from threading import Lock

from backend.app.core.exceptions import AppError, GenerationError
from backend.app.llms.base import BaseLLMProvider
from backend.app.retrieval.context import build_source_context
from evals.checkpoint import EvaluationCheckpoint, create_fingerprint, file_hash
from evals.dataset import DATASET_PATH, load_dataset

ROOT = Path(__file__).resolve().parents[2]
METRIC = "generation"
SCHEMA_VERSION = 1


class PacedProvider(BaseLLMProvider):
    """Throttle provider invocations, preserving the actual model and prompts."""

    def __init__(self, provider, interval):
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("Request interval must be nonnegative.")
        self.provider = provider
        self.interval = interval
        self.last_started = None
        self.calls = 0
        self.wait_seconds = 0.0
        self.failures = []
        self.lock = Lock()

    def _invoke(self, fn, **kwargs):
        with self.lock:
            if self.last_started is not None:
                delay = self.interval - (time.monotonic() - self.last_started)
                if delay > 0:
                    started = time.monotonic()
                    time.sleep(delay)
                    self.wait_seconds += time.monotonic() - started

            self.last_started = time.monotonic()
            self.calls += 1
            try:
                return fn(**kwargs)
            except Exception as exc:
                record = {"type": type(exc).__name__}
                if isinstance(exc, AppError):
                    record.update(
                        code=exc.code,
                        provider_status_code=exc.details.get("status_code"),
                    )
                self.failures.append(record)
                raise

    def generate(self, *, system_prompt, user_prompt):
        return self._invoke(
            self.provider.generate, system_prompt=system_prompt, user_prompt=user_prompt
        )

    def generate_structured(self, *, system_prompt, user_prompt, schema_name, schema):
        return self._invoke(
            self.provider.generate_structured,
            system_prompt=system_prompt, user_prompt=user_prompt,
            schema_name=schema_name, schema=schema,
        )

    def snapshot(self):
        return self.calls, self.wait_seconds, len(self.failures)

    def usage_since(self, before):
        calls, waits, nfailures = before
        return {
            # Method invocations, NOT HTTP attempts or provider token usage.
            "provider_calls": self.calls - calls,
            "throttle_wait_ms": (self.wait_seconds - waits) * 1000,
            "provider_failures": self.failures[nfailures:],
        }


def select_questions(questions, answerable_limit, unanswerable_limit, seed):
    """Independent deterministic strata; larger limits preserve earlier selections."""
    chosen = []
    for answerable, limit in [(True, answerable_limit), (False, unanswerable_limit)]:
        group = sorted(
            (q for q in questions if q.answerable == answerable),
            key=lambda q: q.question_id,
        )
        if not 0 <= limit <= len(group):
            raise ValueError(f"Requested {limit} from a stratum of {len(group)} questions.")
        random.Random(seed + int(answerable)).shuffle(group)
        chosen.extend(group[:limit])
    if not chosen:
        raise ValueError("At least one question is required.")
    return chosen


def build_config(config, *, dataset, seed, top_k, interval, collection_name):
    """Fingerprint inputs and effective code, without recording any API keys."""
    names = (
        "rag_", "retrieval_", "reranker_", "embedding_", "groq_llm_",
        "openai_llm_", "gemini_llm_", "hf_llm_",
    )
    public_settings = {
        name: value
        for name, value in config.model_dump().items()
        if name.startswith(names)
        or name in {"llm_provider", "vector_store_provider", "qdrant_retrieval_mode",
                    "qdrant_hybrid_prefetch_k","qdrant_hnsw_ef",
                    "qdrant_exact_search"}
    }
    paths = [
        path
        for directory in ("agents", "generation", "retrieval", "vectorstores", "embeddings",
                          "llms")
        for path in (ROOT / "backend/app" / directory).rglob("*.py")
    ]
    paths.extend(ROOT / path for path in (
        "backend/app/services/rag_query.py", "backend/app/services/rag_factory.py",
        "backend/app/services/rag_tracing.py",
        "backend/app/core/config.py", "evals/config.py", "evals/checkpoint.py",
        "evals/dataset.py", "evals/models.py", "evals/generation/collect.py",
    ))
    return {
        "schema_version": SCHEMA_VERSION,
        "workflow": config.rag_workflow,
        "dataset_sha256": file_hash(dataset),
        "collection": collection_name,
        "seed": seed,
        "top_k": top_k,
        "request_interval_seconds": interval,
        "settings": public_settings,
        "code_sha256": {
            path.relative_to(ROOT).as_posix(): file_hash(path)
            for path in sorted(set(paths))
        },
    }


def serialize_chunk(chunk):
    # Whitelist only fields used by evaluation; no raw metadata or credentials.
    return {
        "citation_id": chunk.citation_id,
        "rank": chunk.rank,
        "document_id": chunk.document_id,
        "chunk_id": chunk.chunk_id,
        "filename": chunk.filename,
        "page_number": chunk.page_number,
        "content": chunk.content,
    }


def base_row(question, config, fingerprint):
    return {
        "question_id": question.question_id,
        "question_type": question.question_type,
        "question": question.question,
        "answerable": question.answerable,
        "expected_answer": question.expected_answer,
        "answer_facts": list(question.answer_facts),
        "relevant_document_ids": list(question.relevant_document_ids),
        "top_k": config["top_k"],
        "workflow": config["workflow"],
        "fingerprint": fingerprint,
        "dataset_sha256": config["dataset_sha256"],
    }


async def collect_question(service, provider, question, config, fingerprint):
    row = base_row(question, config, fingerprint)
    before = provider.snapshot()
    started = time.perf_counter()
    try:
        # The exact same public service method as the API. The golden answer,
        # answerability, document IDs and gold facts are never passed here.
        result = await service.answer(query=question.question, k=config["top_k"])
    except GenerationError as exc:
        # Invalid/missing citations or empty/invalid outputs are real system
        # failures. Do not convert them into a successful abstention or hide them.
        # Infrastructure/provider errors (including wrapped exceptions) stop and
        # can be retried from the checkpoint rather than becoming benchmark data.
        if "error_type" in exc.details:
            raise
        row.update(
            status="generation_error", error_code=exc.code,
            error_message=exc.message, actual_output=None, grounded=None,
            citations=None, retrieved_chunks=None, generation_context=None,
            cited_sources=None, generation_context_characters=None, diagnostics=None,
        )
    else:
        trace = result.execution_trace
        if trace is None or trace.workflow != config["workflow"]:
            raise RuntimeError("Missing or mismatched production execution trace.")
        if result.retrieved_chunk_count != len(trace.retrieved_chunks):
            raise RuntimeError("Retrieved chunk count differs from execution trace.")
        if result.grounded and not trace.generation_context:
            raise RuntimeError("Grounded answer has no recorded generation context.")
        by_citation = {chunk.citation_id: chunk for chunk in trace.generation_context}
        if any(by_citation.get(chunk.citation_id) != chunk for chunk in result.sources):
            raise RuntimeError("Cited source is not an exact generation-context excerpt.")
        row.update(
            status="ok", error_code=None, error_message=None,
            actual_output=result.answer, grounded=result.grounded,
            citations=list(result.citations),
            retrieved_chunks=[serialize_chunk(chunk) for chunk in trace.retrieved_chunks],
            generation_context=[serialize_chunk(chunk) for chunk in trace.generation_context],
            cited_sources=[serialize_chunk(chunk) for chunk in result.sources],
            generation_context_characters=len(build_source_context(trace.generation_context)),
            diagnostics=trace.diagnostics,
        )

    wall_ms = (time.perf_counter() - started) * 1000
    row.update(provider.usage_since(before))
    row["wall_latency_ms"] = wall_ms
    row["latency_excluding_throttle_ms"] = max(0.0, wall_ms - row["throttle_wait_ms"])
    return row


async def collect_rows(service, provider, questions, config, checkpoint):
    rows = []
    for index, question in enumerate(questions, 1):
        key = question.question_id
        print(f"[{index}/{len(questions)}] {key} ({config['workflow']})")
        if checkpoint.is_completed(key, METRIC):
            row = checkpoint.records[(key, METRIC)]["row"]
            if (
                row["question"] != question.question
                or row["expected_answer"] != question.expected_answer
                or row["question_id"] != key
                or row["fingerprint"] != checkpoint.fingerprint
                or row["workflow"] != config["workflow"]
                or row["top_k"] != config["top_k"]
                or row["status"] not in {"ok", "generation_error"}
            ):
                raise ValueError(f"Checkpoint question changed: {key}")
            print("Loaded from checkpoint.")
        else:
            try:
                row = await collect_question(
                    service, provider, question, config, checkpoint.fingerprint
                )
            except AppError as exc:
                # Do not checkpoint provider outages as successful questions.
                print(f"Stopped on {exc.code}; completed rows are in {checkpoint.path}.")
                raise
            checkpoint.save({
                "question_id": key,
                "metric": METRIC,
                "status": "completed",  # row can be an observed generation error
                "row": row,
            })
            print(f"Status: {row['status']} | Provider calls: {row['provider_calls']}")
        rows.append(row)
    return rows


def summarize(rows):
    ok = [row for row in rows if row["status"] == "ok"]
    summary = {
        "questions": len(rows),
        "answerable_questions": sum(row["answerable"] for row in rows),
        "unanswerable_questions": sum(not row["answerable"] for row in rows),
        "responses": len(ok),
        "generation_errors": len(rows) - len(ok),
        "grounded_responses": sum(row["grounded"] for row in ok),
        # No-context/grounded flags are operational facts, NOT abstention accuracy.
        "ungrounded_responses": sum(not row["grounded"] for row in ok),
        "questions_with_provider_failures": sum(bool(row["provider_failures"]) for row in rows),
        "routing_fallbacks": sum(
            row["diagnostics"].get("route_source") == "fallback" for row in ok
        ),
        "planning_fallbacks": sum(
            row["diagnostics"].get("plan_source") == "fallback" for row in ok
        ),
        "provider_calls": sum(row["provider_calls"] for row in rows),
        "mean_wall_latency_ms": mean(row["wall_latency_ms"] for row in rows),
        "mean_latency_excluding_throttle_ms": mean(
            row["latency_excluding_throttle_ms"] for row in rows
        ),
    }

    if rows and rows[0]["workflow"] == "adaptive":
        summary["execution_paths"] = {
            name: sum(row["diagnostics"].get("execution_path") == name for row in ok)
            for name in ("classic", "agentic")
        }
    return summary


async def run(args):
    from backend.app.core.config import settings
    from backend.app.llms.factory import get_llm_provider
    from backend.app.services.rag_factory import get_rag_query_service
    from evals.config import (
        EXPECTED_COLLECTION, EXPECTED_POINT_COUNT, build_read_only_retrieval_service
    )
    from backend.app.vectorstores.hybrid_schema import hybrid_collection_name

    if (not 1 <= args.top_k <= 20
            or not math.isfinite(args.request_interval) or args.request_interval < 0):
        raise ValueError("Expected top-k in 1-20 and nonnegative request interval.")
    summary_path = args.output.with_suffix(".summary.json")
    paths = [args.output, summary_path, args.checkpoint]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Output, summary and checkpoint paths must be distinct.")
    if args.output.exists() or summary_path.exists():
        raise FileExistsError("Output already exists; choose new output paths.")

    questions = select_questions(
        load_dataset(args.dataset), args.answerable_limit, args.unanswerable_limit, args.seed
    )
    config = settings.model_copy(update={"rag_workflow": args.workflow})
    if config.vector_store_provider != "qdrant":
        raise ValueError("The benchmark requires the production Qdrant provider.")
    collection_name = (
        EXPECTED_COLLECTION if config.qdrant_retrieval_mode == "legacy_dense"
        else hybrid_collection_name(EXPECTED_COLLECTION)
    )
    run_config = build_config(
        config, dataset=args.dataset, seed=args.seed, top_k=args.top_k,
        interval=args.request_interval, collection_name=collection_name,
    )
    run_config.update(
        expected_point_count=EXPECTED_POINT_COUNT,
        remote_qdrant=bool(config.qdrant_url),
    )
    checkpoint = EvaluationCheckpoint(args.checkpoint, create_fingerprint(run_config))

    # Reuse the existing guarded collection and production retrieval factory.
    service = None
    provider = None
    if not all(checkpoint.is_completed(q.question_id, METRIC) for q in questions):
        retrieval = build_read_only_retrieval_service()
        provider = PacedProvider(get_llm_provider(), args.request_interval)
        service = get_rag_query_service(
            retrieval_service=retrieval, llm_provider=provider, config=config
        )
    rows = await collect_rows(service, provider, questions, run_config, checkpoint)

    summary = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump({
            "config": run_config, "fingerprint": checkpoint.fingerprint,
            "selected_question_ids": [q.question_id for q in questions],
            "summary": summary,
            "output_sha256": file_hash(args.output),
            "checkpoint": str(args.checkpoint),
        }, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(summary, indent=2))
    print("Results:", args.output)
    print("Summary:", summary_path)
    print("Checkpoint:", args.checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", choices=["classic", "agentic", "adaptive"], required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--answerable-limit", type=int, default=2)
    parser.add_argument("--unanswerable-limit", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--request-interval", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
