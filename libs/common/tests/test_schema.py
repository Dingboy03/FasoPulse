import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from fasopulse_common import Annotation, Comment, Hierarchy, Position, Post, SchemaError, Source


class PostTests(unittest.TestCase):
    def test_roundtrip(self):
        post = Post("facebook:9", "facebook", "", "flat", url="https://example.org/p/9",
                    published_at="2026-01-05T10:00:00Z", collected_at=datetime(2026, 1, 6, 8, 0))
        self.assertIs(post.source, Source.FACEBOOK)
        self.assertIs(post.hierarchy, Hierarchy.FLAT)
        self.assertEqual(post.published_at, datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc))
        self.assertEqual(Post.from_dict(post.to_dict()), post)
        self.assertEqual(post.to_dict()["published_at"], "2026-01-05T10:00:00+00:00")

    def test_rejects(self):
        with self.assertRaises(SchemaError):
            Post("lefaso:1", "twitter", "t", "nested")
        with self.assertRaises(SchemaError):
            Post("  ", "lefaso", "t", "nested")
        with self.assertRaises(SchemaError):
            Post("lefaso:1", "lefaso", "t", "nested", published_at="hier")

    def test_from_dict_strict(self):
        base = {"post_id": "lefaso:1", "source": "lefaso", "title": "t", "hierarchy": "nested"}
        with self.assertRaisesRegex(SchemaError, "inconnus"):
            Post.from_dict({**base, "nps": 3})
        with self.assertRaisesRegex(SchemaError, "manquants"):
            Post.from_dict({k: v for k, v in base.items() if k != "hierarchy"})
        with self.assertRaises(SchemaError):
            Post.from_dict(["pas", "un", "objet"])

    def test_section(self):
        post = Post.from_dict({"post_id": "lefaso:1", "source": "lefaso", "title": "t", "hierarchy": "nested",
                               "section_id": "4", "section_path": ["Actualités", "Société"]})
        self.assertEqual(post.section_path, ("Actualités", "Société"))
        self.assertEqual(post.to_dict()["section_path"], ["Actualités", "Société"])
        self.assertEqual(Post.from_dict(post.to_dict()), post)
        self.assertEqual(Post("lefaso:2", "lefaso", "t", "flat").section_path, ())
        with self.assertRaises(SchemaError):
            Post("lefaso:1", "lefaso", "t", "nested", section_path="Société")
        with self.assertRaises(SchemaError):
            Post("lefaso:1", "lefaso", "t", "nested", section_path=["Société", ""])

    def test_frozen(self):
        post = Post("lefaso:1", "lefaso", "t", "nested")
        with self.assertRaises(FrozenInstanceError):
            post.title = "autre"


class CommentTests(unittest.TestCase):
    def test_roundtrip(self):
        c = Comment("p:1:2", "p:1", "texte", parent_id="p:1:1", depth=1,
                    created_at=datetime(2026, 3, 1, 14, 5, tzinfo=timezone(timedelta(hours=0))),
                    created_at_raw="1er mars 14:05")
        self.assertEqual(Comment.from_dict(c.to_dict()), c)

    def test_empty_text_allowed(self):
        self.assertEqual(Comment("p:1:1", "p:1", "").text, "")

    def test_hierarchy_rules(self):
        with self.assertRaisesRegex(SchemaError, "propre parent"):
            Comment("p:1:1", "p:1", "x", parent_id="p:1:1")
        with self.assertRaisesRegex(SchemaError, "depth = 0"):
            Comment("p:1:2", "p:1", "x", parent_id="p:1:1", depth=0)
        with self.assertRaisesRegex(SchemaError, "exige un parent_id"):
            Comment("p:1:2", "p:1", "x", depth=2)
        with self.assertRaises(SchemaError):
            Comment("p:1:2", "p:1", "x", depth=-1)
        with self.assertRaises(SchemaError):
            Comment("p:1:2", "p:1", "x", depth=True)
        # parent connu mais profondeur pas encore calculée : admis
        self.assertIsNone(Comment("p:1:2", "p:1", "x", parent_id="p:1:1").depth)

    def test_error_message_hides_text(self):
        secret = "contenu-qui-ne-doit-pas-fuiter"
        with self.assertRaises(SchemaError) as ctx:
            Comment("p:1:1", "p:1", secret, depth=3)
        self.assertNotIn(secret, str(ctx.exception))


class AnnotationTests(unittest.TestCase):
    def test_roundtrip_and_coercion(self):
        a = Annotation("p:1:1", "annot-A", "hors_sujet", ironie=True)
        self.assertIs(a.position, Position.HORS_SUJET)
        self.assertEqual(Annotation.from_dict(a.to_dict()), a)
        self.assertEqual(a.to_dict(), {"comment_id": "p:1:1", "annotator": "annot-A",
                                       "position": "hors_sujet", "ironie": True, "toxique": False,
                                       "annotated_at": None})
        b = Annotation("p:1:1", "annot-A", "neutre", annotated_at="2026-10-28T10:00:00Z")
        self.assertEqual(Annotation.from_dict(b.to_dict()), b)

    def test_rejects(self):
        with self.assertRaises(SchemaError):
            Annotation("p:1:1", "annot-A", "positif")
        with self.assertRaises(SchemaError):
            Annotation("p:1:1", "annot-A", "neutre", toxique=1)

    def test_labels(self):
        self.assertEqual([p.label for p in Position], ["Favorable", "Défavorable", "Neutre", "Hors-sujet"])


if __name__ == "__main__":
    unittest.main()
