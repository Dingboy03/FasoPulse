import json
import tempfile
import unittest
from pathlib import Path

from fasopulse_common import Comment, Hierarchy, Post, read_jsonl, write_jsonl
from fasopulse_anonymizer import cli
from fasopulse_anonymizer.audit import audit
from fasopulse_anonymizer.pipeline import anonymize_corpus
from fasopulse_anonymizer.pseudonym import is_pseudonym, pseudonymize

from . import SALT, mail

POSTS = [Post("lefaso:1", "lefaso", "Le président Kaboré en visite", Hierarchy.NESTED,
              text=f"Contact presse : {mail('presse')} ou 70 11 22 33.")]
COMMENTS = [
    Comment("lefaso:1:1", "lefaso:1", "Bonne visite. Wendkouni Fictif", depth=0, author="Wendkouni Fictif"),
    Comment("lefaso:1:2", "lefaso:1", f"wendkouni fictif tu as tort, écris-moi : {mail()}",
            parent_id="lefaso:1:1", depth=1, author="Merci"),
    Comment("lefaso:1:3", "lefaso:1", "Kaboré doit agir. Merci.", depth=0, author=None),
]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.posts, self.comments, self.report = anonymize_corpus(POSTS, COMMENTS, SALT)

    def test_authors(self):
        self.assertEqual(self.comments[0].author, pseudonymize("Wendkouni Fictif", SALT))
        self.assertTrue(is_pseudonym(self.comments[1].author))
        self.assertIsNone(self.comments[2].author)
        self.assertEqual((self.report.authors_distinct, self.report.anonymous_comments), (2, 1))

    def test_texts(self):
        self.assertEqual(self.comments[0].text, "Bonne visite. [PSEUDO]")
        self.assertEqual(self.comments[1].text, "[PSEUDO] tu as tort, écris-moi : [EMAIL]")
        self.assertEqual(self.comments[2].text, "Kaboré doit agir. Merci.")  # sujet + mot courant conservés
        self.assertEqual(self.posts[0].text, "Contact presse : [EMAIL] ou [TEL].")
        self.assertEqual(self.posts[0].title, POSTS[0].title)

    def test_structure_kept(self):
        for before, after in zip(COMMENTS, self.comments):
            self.assertEqual((after.comment_id, after.parent_id, after.depth), (before.comment_id, before.parent_id, before.depth))

    def test_report(self):
        r = self.report.to_dict()
        self.assertEqual(r["replacements"], {"email": 2, "url": 0, "tel": 1, "pseudo": 2})
        self.assertEqual(r["comments_changed"], 2)
        self.assertNotIn("Wendkouni", json.dumps(r))

    def test_idempotent(self):
        posts2, comments2, report2 = anonymize_corpus(self.posts, self.comments, SALT)
        self.assertEqual(comments2, self.comments)
        self.assertEqual(report2.already_pseudonymized, 2)

    def test_reference_texts(self):
        # pseudo inventé, absent de COMMON_WORDS : masqué… sauf s'il est courant dans le corpus de référence
        comment = Comment("lefaso:1:9", "lefaso:1", "Tilgré a raison", depth=0, author="Tilgré")
        _, out, _ = anonymize_corpus(POSTS, [comment], SALT)
        self.assertEqual(out[0].text, "[PSEUDO] a raison")
        reference = ["on parle de tilgré ici"] * 5 + ["autre chose"] * 300  # mot courant du corpus de référence
        _, out, _ = anonymize_corpus(POSTS, [comment], SALT, reference)
        self.assertEqual(out[0].text, "Tilgré a raison")

    def test_audit(self):
        self.assertEqual(audit(self.posts, self.comments, COMMENTS),
                         {"ok": True, "auteurs_non_pseudonymises": 0, "emails": 0, "telephones": 0,
                          "noms_multi_mots_restants": 0})
        res = audit(POSTS, COMMENTS, COMMENTS)  # sur le brut : tout doit sonner
        self.assertFalse(res["ok"])
        self.assertEqual((res["auteurs_non_pseudonymises"], res["emails"], res["telephones"], res["noms_multi_mots_restants"]),
                         (2, 2, 1, 2))


class CliTests(unittest.TestCase):
    def test_end_to_end(self):
        import contextlib, io
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "raw", Path(d) / "anon"
            write_jsonl(src / "posts.jsonl", POSTS)
            write_jsonl(src / "comments.jsonl", COMMENTS)
            env = Path(d) / ".env"
            env.write_text(f"ANONYMIZATION_SALT={SALT}\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(cli.main([str(src), "--out", str(out), "--env", str(env)]), 0)
            self.assertNotIn("Wendkouni", buf.getvalue())
            self.assertIn("audit : OK", buf.getvalue())
            comments = read_jsonl(out / "comments.jsonl", Comment)
            self.assertTrue(all(c.author is None or is_pseudonym(c.author) for c in comments))
            raw = (out / "comments.jsonl").read_text(encoding="utf-8") + (out / "report.json").read_text(encoding="utf-8")
            self.assertNotIn("Wendkouni", raw)
            self.assertNotIn(chr(64), raw)
            # l'entrée n'est jamais modifiée, et sortie = entrée refusé
            self.assertEqual(read_jsonl(src / "comments.jsonl", Comment), COMMENTS)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(cli.main([str(src), "--out", str(src), "--env", str(env)]), 2)

    def test_missing_salt(self):
        import contextlib, io, os
        err = io.StringIO()
        old = os.environ.pop("ANONYMIZATION_SALT", None)
        try:
            with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(err):
                self.assertEqual(cli.main([d, "--env", str(Path(d) / "absent.env")]), 2)
        finally:
            if old is not None:
                os.environ["ANONYMIZATION_SALT"] = old
        self.assertIn("token_hex", err.getvalue())


if __name__ == "__main__":
    unittest.main()
