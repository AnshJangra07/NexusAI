import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from evals.checkpoint import EvaluationCheckpoint, create_fingerprint, file_hash
from evals.generation.evaluate import (
    build_report, eligibility, load_capture, measured_score, source_blocks,
    test_case_kwargs as case_kwargs, validate_pair,
)


def row(key, workflow="classic", *, answerable=True, error=False):
    chunks = [{
        "citation_id": "S1", "rank": 1, "document_id": "d1", "chunk_id": "c1",
        "filename": "policy.txt", "page_number": 0, "content": "Valid for 18 months.",
    }]
    context = "[S1] | file=policy.txt | page=0 | document_id=d1\nValid for 18 months."
    return {
        "question_id": key, "question_type": "basic" if answerable else "info_not_found",
        "question": "How long is it valid?", "answerable": answerable,
        "expected_answer": "18 months" if answerable else "Information unavailable.",
        "answer_facts": ["18 months"] if answerable else [],
        "relevant_document_ids": ["d1"] if answerable else [],
        "dataset_sha256": "dataset", "workflow": workflow, "top_k": 10,
        "status": "generation_error" if error else "ok", "error_code": "generation_error" if error else None,
        "actual_output": None if error else "18 months [S1]",
        "generation_context": None if error else chunks,
        "generation_context_characters": None if error else len(context),
        "retrieved_chunks": [{"content": "Must not appear in judge context"}],
        "grounded": None if error else True, "provider_calls": 1,
        "wall_latency_ms": 100, "latency_excluding_throttle_ms": 80,
    }


def config(workflow):
    return {
        "schema_version": 1, "workflow": workflow, "top_k": 10,
        "dataset_sha256": "dataset", "settings": {"rag_workflow": workflow},
        "collection": "collection", "code_sha256": {"file": "code"},
    }


def capture(path, workflow, rows):
    cfg = config(workflow)
    fingerprint = create_fingerprint(cfg)
    for record in rows:
        record["fingerprint"] = fingerprint
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    path.with_suffix(".summary.json").write_text(json.dumps({
        "config": cfg, "fingerprint": fingerprint,
        "output_sha256": file_hash(path), "selected_question_ids": [r["question_id"] for r in rows],
    }), encoding="utf-8")
    return load_capture(path, workflow)


class GenerationEvaluationTests(unittest.TestCase):
    def test_exact_context_and_gold_facts(self):
        record = row("q1")
        kwargs = case_kwargs(record)
        self.assertEqual(kwargs["retrieval_context"], source_blocks(record))
        self.assertIn("page=0", kwargs["retrieval_context"][0])
        self.assertNotIn("Must not appear", kwargs["retrieval_context"][0])
        self.assertIn("Reference facts", kwargs["expected_output"])
        record["generation_context_characters"] += 1
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            source_blocks(record)

    def test_eligibility(self):
        self.assertEqual(eligibility(row("q1", error=True), "answer_correctness"), "generation_error")
        self.assertEqual(eligibility(row("q2", answerable=False, error=True), "abstention_correctness"), "generation_error")
        self.assertEqual(eligibility(row("q2", answerable=False), "faithfulness"), "not_applicable")
        self.assertEqual(eligibility(row("q1"), "abstention_correctness"), "not_applicable")
        r = row("q1")
        r["generation_context"] = []
        self.assertEqual(eligibility(r, "faithfulness"), "no_context")

    def test_capture_and_pair_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            left, lm = capture(base / "classic.jsonl", "classic", [row("q1")])
            right, rm = capture(base / "agentic.jsonl", "agentic", [row("q1", "agentic")])
            validate_pair(left, right, lm, rm)
            right["q1"]["expected_answer"] = "changed"
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                validate_pair(left, right, lm, rm)
            right["q1"]["expected_answer"] = left["q1"]["expected_answer"]
            rm["config"]["collection"] = "other"
            with self.assertRaisesRegex(ValueError, "configurations"):
                validate_pair(left, right, lm, rm)
            (base / "classic.jsonl").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_capture(base / "classic.jsonl", "classic")

    def test_failure_adjustment_and_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.jsonl"
            c = EvaluationCheckpoint(path, "fp")
            captures = {
                "classic": {"q1": row("q1", error=True), "q2": row("q2")},
                "agentic": {"q1": row("q1", "agentic"), "q2": row("q2", "agentic")},
            }
            for workflow, key, score in [("classic", "q2", 1.0), ("agentic", "q1", 0.5),
                                         ("agentic", "q2", 0.8)]:
                c.save({"question_id": key, "metric": f"{workflow}:answer_correctness",
                        "status": "completed", "score": score})
            # Reload from disk; IDs of workflows cannot collide.
            c = EvaluationCheckpoint(path, "fp")
            report = build_report(captures, ["answer_correctness"], c, {}, {})
            summary = report["summary"]
            self.assertEqual(summary["classic"]["answer_correctness"]["mean_score"], 1.0)
            self.assertEqual(summary["classic"]["answer_correctness"]["pipeline_adjusted_mean"], 0.5)
            self.assertEqual(summary["agentic"]["answer_correctness"]["pipeline_adjusted_mean"], 0.65)
            self.assertAlmostEqual(report["paired_comparison"]["answer_correctness"]
                                   ["common_scored_mean_delta_agentic_minus_classic"], -0.2)
            self.assertAlmostEqual(report["paired_comparison"]["answer_correctness"]
                                   ["pipeline_adjusted_mean_delta_agentic_minus_classic"], 0.15)
            self.assertTrue(report["complete"])
            self.assertFalse(c.is_completed("q1", "classic:answer_correctness"))

    def test_judge_failure_not_zero_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            c = EvaluationCheckpoint(Path(directory) / "checkpoint.jsonl", "fp")
            captures = {"classic": {"q1": row("q1")},
                        "agentic": {"q1": row("q1", "agentic")}}
            c.save({"question_id": "q1", "metric": "classic:answer_correctness",
                    "status": "failed", "score": None})
            report = build_report(captures, ["answer_correctness"], c, {}, {})
            self.assertFalse(report["complete"])
            self.assertIsNone(report["summary"]["classic"]["answer_correctness"]["pipeline_adjusted_mean"])
            self.assertFalse(c.is_completed("q1", "classic:answer_correctness"))
            self.assertEqual(report["summary"]["agentic"]["answer_correctness"]["pending"], 1)
            c.save({"question_id": "q1", "metric": "classic:answer_correctness",
                    "status": "completed", "score": 0.7})
            self.assertTrue(c.is_completed("q1", "classic:answer_correctness"))

    def test_unanswerable_generation_errors_are_not_abstentions(self):
        with tempfile.TemporaryDirectory() as directory:
            c = EvaluationCheckpoint(Path(directory) / "checkpoint.jsonl", "fp")
            captures = {"classic": {"q1": row("q1", answerable=False, error=True)},
                        "agentic": {"q1": row("q1", "agentic", answerable=False, error=True)}}
            report = build_report(captures, ["abstention_correctness"], c, {}, {})
            for workflow in captures:
                s = report["summary"][workflow]["abstention_correctness"]
                self.assertEqual(s["scored"], 0)
                self.assertIsNone(s["mean_score"])
                self.assertEqual(s["pipeline_adjusted_mean"], 0.0)
            self.assertTrue(report["complete"])

    def test_invalid_metric_scores(self):
        for score in (None, -0.1, 1.1, float("nan"), True):
            with self.assertRaises(ValueError):
                measured_score(SimpleNamespace(score=score))
        self.assertEqual(measured_score(SimpleNamespace(score=0.7)), 0.7)
        with self.assertRaises(ValueError):
            measured_score(SimpleNamespace(score=0.7, error="failure"))


if __name__ == "__main__":
    unittest.main()
