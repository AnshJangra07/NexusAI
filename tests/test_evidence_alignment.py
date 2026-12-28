import unittest

from evals.evidence.alignment import SourceMap
from evals.evidence.evaluate import score


def source(start, content):
    return dict(document_id="d", start_index=start, content=content)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.mapping = SourceMap([source(0, "policy: valid for"), source(8, "valid for 18 months")])
        self.facts = [{"alternatives": [[dict(document_id="d", start=8,
                                              quote="valid for 18 months")]]}]

    def test_union_across_new_chunk_boundaries(self):
        rows = [source(0, "18 months"), source(0, "policy: valid for")]
        self.assertEqual(score(self.facts, rows, 2, self.mapping)[1], [])
        self.assertEqual(score(self.facts, rows, 1, self.mapping)[1], [1])

    def test_missing_word(self):
        rows = [source(0, "policy: valid"), source(0, "18 months")]
        self.assertEqual(score(self.facts, rows, 2, self.mapping)[1], [1])

    def test_overlap_conflict(self):
        with self.assertRaises(ValueError):
            SourceMap([source(0, "abc"), source(1, "xd")])

    def test_repeated_and_unknown(self):
        m = SourceMap([source(0, "abc abc"), source(12, "ghi")])
        for text in ["abc", "abc abc ghi"]:
            with self.assertRaises(ValueError):
                m.ranges([source(0, text)])

    def test_wrong_offset(self):
        with self.assertRaises(ValueError):
            self.mapping.locate("d", 9, "valid for")
