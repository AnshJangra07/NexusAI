import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from evals.evidence.evaluate import score, validate
from evals.evidence.export_sources import SCOPE, extract


def span(text, doc="d"):
    return dict(document_id=doc, quote=text)


def chunk(text, doc="d"):
    return dict(document_id=doc, content=text)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.facts = [dict(fact="duration", alternatives=[[span("valid 18 months")]]),
                      dict(fact="owner", alternatives=[[span("team A"), span("team B", "b")],
                                                        [span("A and B")]])]

    def test_wrong_passage_and_wrong_document(self):
        metrics, _ = score(self.facts, [chunk("other"), chunk("valid 18 months", "b")], 5)
        self.assertEqual(metrics["EvidenceHit@5"], 0)

    def test_duplicate_and_cutoff(self):
        rows = [chunk("valid  18\nmonths")] * 5 + [chunk("A and B")]
        self.assertEqual(score(self.facts, rows, 5)[0]["EvidenceRecall@5"], 0.5)
        self.assertEqual(score(self.facts, rows, 10)[0]["FullEvidenceCoverage@10"], 1)

    def test_multiple_required_passages(self):
        rows = [chunk("team A"), chunk("team B", "b")]
        self.assertEqual(score(self.facts, rows[:1], 5)[1], [1, 2])
        self.assertEqual(score(self.facts, rows, 5)[1], [1])

    def test_labels_must_be_complete_and_grounded(self):
        q = SimpleNamespace(answer_facts=["duration"], relevant_document_ids=["d"], question_id="q")
        label = dict(facts=self.facts[:1], reviewed=True)
        validate(q, label, {"d": ["valid 18 months"]})
        for bad in (dict(label, facts=[]), dict(label, reviewed=False), label):
            with self.assertRaises(ValueError):
                validate(q, bad, {"d": ["no support"]})

    def test_scoped_pagination(self):
        client = Mock()
        client.count.return_value.count = 2
        def point(doc):
            return SimpleNamespace(payload=dict(metadata=dict(SCOPE, document_id=doc),
                                                page_content="example", secret="private"))
        client.scroll.side_effect = [([point("d")], 0), ([point("other")], None)]
        rows = extract(client, "collection", {"d"}, 2)
        self.assertEqual(len(rows), 1)
        self.assertNotIn("secret", rows[0])
        self.assertFalse(client.scroll.call_args.kwargs["with_vectors"])

    def test_reject_wrong_namespace(self):
        client = Mock()
        client.count.return_value.count = 1
        client.scroll.return_value = ([SimpleNamespace(payload={})], None)
        with self.assertRaisesRegex(ValueError, "namespace"):
            extract(client, "collection", {"d"}, 1)
