import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from evals.corpus import (
    BASE_COLLECTION, BASE_KB, EMBEDDING_MODEL, ORG, USER,
    active_corpus, collection_for, sha256_bytes,
)
from evals.runners.prepare_multisource import (
    document_versions, register_member, sample_ids, select_questions,
)


def row(i, source="jira", kind="basic", ids=None):
    return {"question_id": f"q{i:03}", "question_type": kind,
            "source_types": [source], "expected_doc_ids": ids or []}


class CorpusTests(unittest.TestCase):
    def test_namespace_and_default(self):
        self.assertEqual(collection_for(BASE_KB), BASE_COLLECTION)
        with patch.dict(os.environ, {"EVAL_CORPUS_MANIFEST": ""}):
            self.assertIsNone(active_corpus())

    def test_manifest_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            dataset = folder / "questions.jsonl"
            dataset.write_bytes(b"{}\n")
            manifest = folder / "manifest.json"
            kb = "erb-multisource-" + "a" * 16
            manifest.write_text(json.dumps({
                "schema_version": 1, "knowledge_base_id": kb,
                "collection": collection_for(kb), "organization_id": ORG,
                "user_id": USER, "embedding_model": EMBEDDING_MODEL,
                "dimension": 1024, "point_count": 10000,
                "dataset_sha256": sha256_bytes(dataset.read_bytes()),
            }))
            with patch.dict(os.environ, {"EVAL_CORPUS_MANIFEST": str(manifest)}):
                self.assertEqual(active_corpus()["dataset_path"], dataset)
                dataset.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    active_corpus()

    def test_selection_preserves_baseline(self):
        upstream = [row(i, "slack", ids=["slack"]) for i in range(500)]
        upstream[0] = row(0, "jira", ids=["jira"])
        upstream[1] = row(1, "github", ids=["github"])
        upstream[2] = row(2, "confluence", kind="high_level")
        upstream[3] = row(3, kind="info_not_found")
        saved = row(4, "confluence", ids=["old"])
        result = select_questions(upstream, [saved])
        self.assertEqual([r["question_id"] for r in result], ["q000", "q001", "q003", "q004"])
        self.assertEqual(result[-1], saved)

    def test_duplicate_archive_entries_preserve_distinct_text(self):
        doc_id = "dsid_" + "a" * 32
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "documents.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr(doc_id + "__one.txt", "Example\r\ncontent")
                archive.writestr(doc_id + "__copy.txt", "Example\ncontent")
                archive.writestr(doc_id + "__different.txt", "Different text")
            with ZipFile(path) as archive:
                inventory = {}
                sources = {"jira": set(), "github": set()}
                a, b, c = archive.infolist()
                self.assertFalse(register_member(inventory, sources, "jira", archive, a))
                self.assertTrue(register_member(inventory, sources, "jira", archive, b))
                self.assertTrue(register_member(inventory, sources, "github", archive, c))
                self.assertEqual(sources, {"jira": {doc_id}, "github": set()})
                versions = list(document_versions(inventory[doc_id]))
                self.assertEqual([v[2] for v in versions], ["Example\ncontent", "Different text"])
                self.assertEqual([v[0] for v in versions], ["jira", "github"])

    def test_sampling_includes_gold_and_is_reproducible(self):
        ids = {"a", "b", "c", "d", "e"}
        result = sample_ids(ids, {"e"}, limit=3)
        self.assertEqual(len(set(result)), 3)
        self.assertIn("e", result)
        self.assertEqual(result, sample_ids(set(reversed(sorted(ids))), {"e"}, limit=3))
        with self.assertRaises(ValueError):
            sample_ids(ids, {"a", "b"}, limit=1)
        with self.assertRaises(ValueError):
            sample_ids(ids, {"missing"}, limit=3)


if __name__ == "__main__":
    unittest.main()
