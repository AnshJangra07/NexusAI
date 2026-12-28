import json
import unittest
from pathlib import Path

from evals.dataset import load_retrieval_dataset
from evals.evidence.evaluate import CONSTRAINTS, index, retrieval_facts


class EvidenceFull(unittest.TestCase):
    def test_dataset_partition(self):
        qs = {q.question_id: q for q in load_retrieval_dataset()}
        gold = index(Path(__file__).resolve().parents[1] / "evals/evidence/anchors.jsonl")
        exclusions = json.loads(CONSTRAINTS.read_text(encoding="utf-8"))
        self.assertEqual(set(qs), set(gold))
        self.assertTrue(set(exclusions) <= set(qs))
        count = 0
        for key, q in qs.items():
            facts = gold[key]["facts"]
            self.assertEqual([f["fact"] for f in facts], retrieval_facts(q, exclusions))
            count += len(facts)
            for f in facts:
                self.assertTrue(f["alternatives"])
                for group in f["alternatives"]:
                    self.assertTrue(group)
                    for span in group:
                        self.assertIn(span["document_id"], q.relevant_document_ids)
                        self.assertTrue(span["quote"].strip())
                        self.assertGreaterEqual(span["start"], 0)
        self.assertEqual((len(qs), count, sum(map(len, exclusions.values()))), (64, 497, 59))

    def test_positive_fact_cannot_be_dropped(self):
        q = load_retrieval_dataset()[0]
        with self.assertRaises(ValueError):
            retrieval_facts(q, {q.question_id: [q.answer_facts[0]]})

    def test_unknown_constraint(self):
        q = load_retrieval_dataset()[0]
        with self.assertRaises(ValueError):
            retrieval_facts(q, {q.question_id: ["Do not invent evidence"]})
