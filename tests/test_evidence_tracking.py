from unittest import TestCase

from evals.tracking.evidence import KEYS, prepare_evidence


class TrackingTests(TestCase):
    def setUp(self):
        self.report = dict(scored=1, total=1, summary=dict.fromkeys(KEYS, 0),
                           retrieval_facts=1, answer_constraints=0, deepeval=True,
                           sha256={}, label_status="provisional",
                           details={"q": dict(question_type="basic", metrics=dict.fromkeys(KEYS, 0),
                                              doc_hit={"5": False, "10": True})})

    def test_complete(self):
        metrics, params, tags = prepare_evidence(self.report)
        self.assertEqual(metrics["DocumentHitWithoutEvidence@10_count"], 1)
        self.assertEqual(metrics["by_type/basic/EvidenceRecall@5"], 0)
        self.assertEqual(tags["evaluation_status"], "complete")
        self.assertTrue(params["deepeval"])

    def test_partial(self):
        self.report["total"] = 64
        self.assertEqual(prepare_evidence(self.report)[2]["evaluation_status"], "partial")

    def test_reject_wrong_mean(self):
        self.report["summary"]["EvidenceHit@5"] = 1
        with self.assertRaises(ValueError):
            prepare_evidence(self.report)

    def test_reject_invalid_score(self):
        self.report["details"]["q"]["metrics"]["EvidenceRecall@10"] = float("nan")
        with self.assertRaises(ValueError):
            prepare_evidence(self.report)
