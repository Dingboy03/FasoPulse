import tempfile
import unittest
from pathlib import Path

from fasopulse_common import Annotation, Comment, Post, SchemaError, iter_jsonl, read_jsonl, write_jsonl

from .fixtures import POST_NESTED, nested_comments


class JsonlTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_roundtrip(self):
        comments = nested_comments()
        self.assertEqual(write_jsonl(self.dir / "sub" / "comments.jsonl", comments), 4)
        self.assertEqual(read_jsonl(self.dir / "sub" / "comments.jsonl", Comment), comments)
        write_jsonl(self.dir / "posts.jsonl", [POST_NESTED])
        self.assertEqual(read_jsonl(self.dir / "posts.jsonl", Post), [POST_NESTED])

    def test_utf8_kept(self):
        path = self.dir / "c.jsonl"
        write_jsonl(path, [Comment("p:1", "p", "Défavorable à 100 %")])
        raw = path.read_bytes()
        self.assertIn("Défavorable".encode("utf-8"), raw)
        self.assertNotIn(b"\r\n", raw)

    def test_blank_lines_and_errors(self):
        path = self.dir / "a.jsonl"
        path.write_text('\n{"comment_id": "p:1", "annotator": "A", "position": "neutre"}\n\n', encoding="utf-8")
        self.assertEqual(len(read_jsonl(path, Annotation)), 1)
        path.write_text('{"comment_id": "p:1", "annotator": "A", "position": "neutre"}\n{oops\n', encoding="utf-8")
        with self.assertRaisesRegex(SchemaError, r"a\.jsonl:2 : JSON invalide"):
            read_jsonl(path, Annotation)
        path.write_text('{"comment_id": "p:1", "annotator": "A", "position": "positif"}\n', encoding="utf-8")
        with self.assertRaisesRegex(SchemaError, r"a\.jsonl:1 : position"):
            list(iter_jsonl(path, Annotation))


if __name__ == "__main__":
    unittest.main()
