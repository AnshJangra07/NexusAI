"""Offline quality gates: no DeepEval, Qdrant, or model calls."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals.regression import check_run, load_run, main, write_json
from evals.thresholds import METRICS, load_policy


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "questions.jsonl"
        self.results = self.root / "results.jsonl"
        self.report = self.root / "report.json"
        dataset_rows = []
        raw_rows = []
        cases = []
        scores = dict.fromkeys(METRICS, 1.0)
        scores["Precision@5"] = 0.2
        scores["Precision@10"] = 0.1
        for i in range(2):
            qid = f"q{i}"
            dataset_rows.append({
                "question_id": qid,
                "question_type": "basic",
                "source_types": ["confluence"],
                "question": f"Question {i}",
                "gold_answer": "Answer",
                "expected_doc_ids": [f"d{i}"],
                "answer_facts": ["Fact"],
            })
            common = {
                "question_id": qid,
                "question_type": "basic",
                "question": f"Question {i}",
                "expected_answer": "Answer",
                "latency_ms": 4000 + i,
            }
            raw_rows.append({
                **common,
                "answer_facts": ["Fact"],
                "relevant_document_ids": [f"d{i}"],
                "top_k": 10,
                "retrieved_chunks": [],
            })
            cases.append({
                **common,
                "metrics": [
                    {"name": name, "score": value, "error": None}
                    for name, value in scores.items()
                ],
            })
        dataset_rows.append({
            "question_id": "unanswerable",
            "question_type": "info_not_found",
            "source_types": [],
            "question": "Unknown?",
            "gold_answer": "Not found",
            "expected_doc_ids": [],
            "answer_facts": [],
        })
        self.dataset.write_text(
            "\n".join(json.dumps(row) for row in dataset_rows), encoding="utf-8"
        )
        self.results.write_text(
            "\n".join(json.dumps(row) for row in raw_rows), encoding="utf-8"
        )
        self.report.write_text(
            json.dumps({"questions_evaluated": 2, "metrics": scores, "test_results": cases}),
            encoding="utf-8",
        )

    def load(self):
        return load_run(self.report, self.results, self.dataset)

    def test_legacy_report_passes_and_latency_is_monitor_only(self):
        run = self.load()
        gate = check_run(run, load_policy())
        self.assertTrue(gate["passed"])
        self.assertTrue(gate["legacy_report_without_input_hash"])
        self.assertEqual(gate["latency_ms"]["p95"], 4001)
        latency = next(c for c in gate["checks"] if c["type"] == "latency")
        self.assertFalse(latency["passed"])
        self.assertFalse(latency["blocking"])

    def test_partial_dataset_rejected(self):
        lines = self.results.read_text(encoding="utf-8").splitlines()
        self.results.write_text(lines[0], encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Question IDs differ"):
            self.load()

    def test_report_and_raw_mismatch_rejected(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["test_results"][0]["latency_ms"] += 100
        self.report.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "latency mismatch"):
            self.load()

    def test_inconsistent_mean_rejected(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["metrics"]["Recall@5"] = 0.99
        self.report.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.load()

    def test_regression_gate_and_paired_changes(self):
        baseline = self.load()
        current = copy.deepcopy(baseline)
        current["question_scores"]["q0"]["Precision@5"] = 0.1
        current["metrics"]["Precision@5"] = 0.15
        gate = check_run(current, load_policy(), baseline)
        self.assertFalse(gate["passed"])
        self.assertEqual(
            gate["paired_question_changes"]["Precision@5"]["regressed"][0]["question_id"], "q0"
        )
        self.assertTrue(all(
            check["passed"] for check in gate["checks"] if check["type"] == "minimum"
        ))

    def test_baseline_dataset_change_rejected(self):
        baseline = self.load()
        current = copy.deepcopy(baseline)
        current["dataset_fingerprint"] = "different"
        with self.assertRaisesRegex(ValueError, "datasets differ"):
            check_run(current, load_policy(), baseline)

    def test_cli_freeze_and_check_exit_codes(self):
        baseline = self.root / "baseline.json"
        output = self.root / "gate.json"
        common = [
            "--report", str(self.report),
            "--results", str(self.results),
            "--dataset", str(self.dataset),
        ]
        with patch("sys.argv", ["regression", "freeze", *common,
                               "--name", "test", "--output", str(baseline)]):
            self.assertEqual(main(), 0)
        with patch("sys.argv", ["regression", "check", *common,
                               "--baseline", str(baseline), "--output", str(output)]):
            self.assertEqual(main(), 0)

        # Enforce the latency budget to demonstrate nonzero CI status.
        policy = self.root / "policy.yaml"
        config = load_policy()
        config["latency"]["enforce"] = True
        policy.write_text(json.dumps(config), encoding="utf-8")
        with patch("sys.argv", ["regression", "check", *common, "--policy", str(policy),
                               "--output", str(self.root / "failed_gate.json")]):
            self.assertEqual(main(), 1)

        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            write_json(baseline, {})


if __name__ == "__main__":
    unittest.main()
