import unittest
from datetime import datetime, timezone

from fasopulse_common import Hierarchy
from fasopulse_collector.parser import ParseError, parse_article

from . import fixtures as fx

REF = datetime(2026, 10, 27, 12, 0, tzinfo=timezone.utc)


class ArticleFieldsTests(unittest.TestCase):
    def setUp(self):
        self.r = parse_article(fx.page(forum_html="", count=0), collected_at=REF)

    def test_post(self):
        p = self.r.post
        self.assertEqual(p.post_id, "lefaso:900001")
        self.assertEqual(p.url, "https://lefaso.net/spip.php?article900001")
        self.assertEqual(p.title, "Titre : article fictif")  # nbsp et marque LRM nettoyés
        self.assertEqual(p.section_id, "4")
        self.assertEqual(p.section_path, ("Actualités", "Société"))
        self.assertEqual(p.published_at, datetime(2025, 11, 18, 23, 15, tzinfo=timezone.utc))
        self.assertEqual(p.collected_at, REF)

    def test_body(self):
        self.assertEqual(self.r.post.text, "Chapô fictif.\nPremier paragraphe.\nSecond paragraphe.")

    def test_no_comments(self):
        self.assertEqual(self.r.comments, [])
        self.assertEqual(self.r.announced_count, 0)
        self.assertEqual(self.r.warnings, [])

    def test_closed_forum(self):
        r = parse_article(fx.page(), collected_at=REF)
        self.assertIsNone(r.announced_count)
        self.assertEqual(r.comments, [])

    def test_not_an_article(self):
        with self.assertRaises(ParseError):
            parse_article("<html><body><p>rien</p></body></html>", collected_at=REF)

    def test_id_from_url_when_no_canonical(self):
        html = fx.page().replace('<link rel="canonical" href="https://lefaso.net/spip.php?article900001">', "")
        self.assertEqual(parse_article(html, collected_at=REF, url="spip.php?article42").post.post_id, "lefaso:42")

    def test_missing_parts_warn(self):
        html = fx.page(published="Mis en ligne hier", crumbs=(), body="", chapo="")
        r = parse_article(html, collected_at=REF)
        self.assertEqual(set(r.warnings), {"rubrique introuvable", "date d'article introuvable", "corps d'article introuvable"})


class CommentTreeTests(unittest.TestCase):
    def forum(self):
        return (
            fx.thread("11", "Racine un", replies=[("12", "Réponse à un", [("13", "Réponse à la réponse")]),
                                                  ("14", "Autre réponse")])
            + fx.thread("21", "Racine deux", author=None, date="17 octobre\xa020:13")
        )

    def test_nested_tree(self):
        r = parse_article(fx.page(forum_html=self.forum(), count=5), collected_at=REF)
        self.assertIs(r.post.hierarchy, Hierarchy.NESTED)
        got = {c.comment_id.rsplit(":", 1)[1]: (c.parent_id and c.parent_id.rsplit(":", 1)[1], c.depth) for c in r.comments}
        self.assertEqual(got, {"11": (None, 0), "12": ("11", 1), "13": ("12", 2), "14": ("11", 1), "21": (None, 0)})
        self.assertEqual([c.comment_id for c in r.comments],
                         [f"lefaso:900001:{i}" for i in ("11", "12", "13", "14", "21")])
        self.assertEqual(r.warnings, [])

    def test_comment_fields(self):
        r = parse_article(fx.page(forum_html=self.forum(), count=5), collected_at=REF)
        first, anon = r.comments[0], r.comments[-1]
        self.assertEqual(first.text, "Racine un")
        self.assertEqual(first.author, "Lecteur Fictif")
        self.assertEqual(first.created_at, datetime(2025, 11, 18, 11, 59, tzinfo=timezone.utc))
        self.assertEqual(first.created_at_raw, "18 novembre 2025 11:59")
        self.assertIsNone(anon.author)
        self.assertEqual(anon.created_at, datetime(2026, 10, 17, 20, 13, tzinfo=timezone.utc))

    def test_flat_old_article(self):
        forum = fx.thread("1", "Un", date="26 août 2015\xa016:32") + fx.thread("2", "Deux", date="26 août 2015\xa016:35")
        html = fx.page(forum_html=forum, count=2, published="Publié le jeudi 27 août 2015 à 05h30min")
        r = parse_article(html, collected_at=REF)
        self.assertIs(r.post.hierarchy, Hierarchy.FLAT)
        self.assertTrue(all(c.parent_id is None and c.depth is None for c in r.comments))

    def test_recent_without_replies_is_nested(self):
        r = parse_article(fx.page(forum_html=fx.thread("1", "Un"), count=1), collected_at=REF)
        self.assertIs(r.post.hierarchy, Hierarchy.NESTED)
        self.assertEqual(r.comments[0].depth, 0)

    def test_old_article_with_replies_is_nested(self):
        forum = fx.thread("1", "Un", replies=[("2", "Deux")])
        r = parse_article(fx.page(forum_html=forum, count=2, published="Publié le 3 juin 2016 à 10h00min"), collected_at=REF)
        self.assertIs(r.post.hierarchy, Hierarchy.NESTED)

    def test_count_mismatch_warns(self):
        r = parse_article(fx.page(forum_html=fx.thread("1", "Un"), count=3), collected_at=REF)
        self.assertIn("compteur annoncé 3 ≠ 1 commentaires lus", r.warnings)

    def test_duplicate_and_undated(self):
        forum = fx.thread("1", "Un") + fx.thread("1", "Copie", date="hier")
        r = parse_article(fx.page(forum_html=forum, count=2), collected_at=REF)
        self.assertEqual(len(r.comments), 1)
        self.assertIn("commentaire en double ignoré (1)", r.warnings)

    def test_multiline_text(self):
        r = parse_article(fx.page(forum_html=fx.thread("1", "Ligne un<br>  ligne\xa0deux<br><br>"), count=1), collected_at=REF)
        self.assertEqual(r.comments[0].text, "Ligne un\nligne deux")

    def test_warnings_never_contain_text(self):
        secret = "contenu-prive-qui-ne-doit-pas-fuiter"
        forum = fx.thread("1", secret, author=secret, date=secret)
        r = parse_article(fx.page(forum_html=forum, count=9), collected_at=REF)
        self.assertTrue(r.warnings)
        self.assertFalse(any(secret in w for w in r.warnings))


if __name__ == "__main__":
    unittest.main()
