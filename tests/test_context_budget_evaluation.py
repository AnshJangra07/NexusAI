import unittest

from backend.app.retrieval.context import format_source_chunk
from evals.evidence.alignment import SourceMap
from evals.evidence.evaluate_context import (
    build_result,
    compare_budget,
    lossless,
    measure,
    summarize,
    validate_budgets,
)


def example():
    first = "Access expires after 30 days."
    second = "Extensions require security approval."
    row = {
        "question_id": "q1",
        "question": "What is the expiry and extension policy?",
        "top_k": 10,
        "retrieved_chunks": [
            {"rank": 1, "citation_id": "S1", "document_id": "d1",
             "chunk_id": "c1", "content": first, "filename": "policy.txt"},
            {"rank": 2, "citation_id": "S2", "document_id": "d2",
             "chunk_id": "c2", "content": second},
        ],
    }
    source_map = SourceMap([
        {"document_id": "d1", "chunk_id": "c1", "start_index": 0, "content": first},
        {"document_id": "d2", "chunk_id": "c2", "start_index": 0, "content": second},
    ])
    facts = [
        {"fact": text, "alternatives": [[
            {"document_id": doc, "quote": text, "start": 0}
        ]]}
        for doc, text in [("d1", first), ("d2", second)]
    ]
    return row, facts, source_map


class ContextBudgetTests(unittest.TestCase):
    def setUp(self):
        row, self.facts, self.source_map = example()
        self.result = build_result(row)
        self.before = measure(self.result, self.facts, self.source_map)

    def compare(self, budget, generation_limit=24_000):
        return compare_budget(
            self.result, self.before, self.facts, self.source_map,
            budget, generation_limit,
        )

    def test_exact_budget_preserves_all_evidence(self):
        after = self.compare(len(self.result.context))
        self.assertEqual(after["metrics"]["EvidenceRecall@10"], 1.0)
        self.assertEqual(after["citations"], ["S1", "S2"])
        self.assertEqual(after["lost_fact_numbers"], [])
        self.assertEqual(after["characters"], len(self.result.context))

    def test_tight_budget_loses_fact_not_just_document(self):
        budget = len(format_source_chunk(self.result.chunks[0]))
        after = self.compare(budget)
        self.assertEqual(after["characters"], budget)
        self.assertEqual(after["metrics"]["EvidenceRecall@10"], 0.5)
        self.assertEqual(after["lost_fact_numbers"], [2])
        self.assertTrue(after["lost_full_coverage"])
        self.assertEqual(after["budget_excluded_citations"], ["S2"])
        self.assertEqual(self.before["citations"], ["S1", "S2"])

    def test_generation_limit_and_new_empty_context(self):
        after = self.compare(24000, generation_limit=1)
        summary = summarize({"q1": after}, {"q1": self.before})
        self.assertEqual(summary["new_empty_contexts"], ["q1"])
        self.assertFalse(lossless(summary))

    def test_duplicate_count_and_paired_retention(self):
        row, facts, source_map = example()
        duplicate = dict(row["retrieved_chunks"][0], rank=3, citation_id="S3")
        row["retrieved_chunks"].append(duplicate)
        result = build_result(row)
        before = measure(result, facts, source_map)
        after = compare_budget(result, before, facts, source_map, 24_000, 24_000)
        summary = summarize({"q1": after}, {"q1": before})
        self.assertEqual(after["duplicate_citations"], ["S3"])
        self.assertEqual(summary["evidence_retention"], 1.0)
        self.assertEqual(summary["duplicates_removed"], 1)
        self.assertGreater(summary["character_reduction"], 0.0)
        self.assertTrue(lossless(summary))

    def test_zero_baseline_coverage_has_undefined_retention(self):
        facts = [self.facts[1]]
        result = build_result({
            "question_id": "q2",
            "question": self.result.query,
            "top_k": 10,
            "retrieved_chunks": example()[0]["retrieved_chunks"][:1],
        })
        before = measure(result, facts, self.source_map)
        after = compare_budget(result, before, facts, self.source_map, 24000, 24000)
        summary = summarize({"q2": after}, {"q2": before})
        self.assertIsNone(summary["evidence_retention"])
        self.assertTrue(lossless(summary))

    def test_reject_invalid_rows_and_budgets(self):
        row, _, _ = example()
        row["top_k"] = 20
        with self.assertRaises(ValueError):
            build_result(row)
        row["top_k"] = 10
        row["retrieved_chunks"][1]["citation_id"] = "S1"
        with self.assertRaises(ValueError):
            build_result(row)
        self.assertEqual(validate_budgets([24000, 12000], 24000), [12000, 24000])
        for budgets in ([0], [24001], [12000, 12000], []):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                validate_budgets(budgets, 24000)


if __name__ == "__main__":
    unittest.main()
