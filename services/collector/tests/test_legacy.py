import unittest
from datetime import datetime, timezone

from fasopulse_common import Hierarchy
from fasopulse_collector.legacy import convert_legacy

TS = 1440606720  # 2015-08-26 16:32 UTC


def rec(aid, comments, summary="Chapô fictif.", contenu="Corps   fictif.\nSuite."):
    return {"url": f"https://lefaso.net//spip.php?article{aid}",
            "article": {"titre": "Titre\xa0fictif", "date": None, "summary": summary, "contenu": contenu},
            "commentaires": comments}


def com(text, author="Lecteur Fictif", date=TS):
    return {"auteur": author, "date": date, "content": text}


class LegacyTests(unittest.TestCase):
    def test_conversion(self):
        posts, comments, report = convert_legacy([rec("7", [com("Un"), com("Deux", author=None, date=None)])])
        p = posts[0]
        self.assertEqual((p.post_id, p.url, p.title), ("lefaso:7", "https://lefaso.net/spip.php?article7", "Titre fictif"))
        self.assertIs(p.hierarchy, Hierarchy.FLAT)
        self.assertEqual(p.text, "Chapô fictif.\nCorps fictif.\nSuite.")
        self.assertIsNone(p.published_at)
        self.assertEqual(comments[0].created_at, datetime(2015, 8, 26, 16, 32, tzinfo=timezone.utc))
        self.assertTrue(comments[0].comment_id.startswith("lefaso:7:L"))
        self.assertTrue(all(c.parent_id is None and c.depth is None for c in comments))
        self.assertIsNone(comments[1].author)
        self.assertEqual(report["commentaires_sans_date"], 1)

    def test_placeholder_summary(self):
        posts, _, _ = convert_legacy([rec("7", [], summary="Pas de Résumé")])
        self.assertEqual(posts[0].text, "Corps fictif.\nSuite.")

    def test_duplicates_and_empty(self):
        records = [rec("7", [com("Un"), com("Un"), com("   ")]), rec("7", [com("Un"), com("Trois")]), {"url": "x"}]
        posts, comments, report = convert_legacy(records)
        self.assertEqual(len(posts), 1)
        self.assertEqual([c.text for c in comments], ["Un", "Trois"])
        self.assertEqual((report["doublons_retires"], report["commentaires_vides_retires"], report["articles_fusionnes"],
                          report["records_sans_id"]), (2, 1, 1, 1))

    def test_repost_is_duplicate(self):
        _, comments, report = convert_legacy([rec("7", [com("Un"), com("Un", author="lecteur  fictif", date=TS + 600)])])
        self.assertEqual(len(comments), 1)
        self.assertEqual(comments[0].created_at.timestamp(), TS)  # le premier est gardé
        self.assertEqual(report["doublons_retires"], 1)

    def test_anonymous_not_merged_across_dates(self):
        _, comments, _ = convert_legacy([rec("7", [com("Merci", author=None), com("Merci", author=None, date=TS + 600)])])
        self.assertEqual(len(comments), 2)

    def test_stable_ids(self):
        a = convert_legacy([rec("7", [com("Un")])])[1][0].comment_id
        self.assertEqual(a, convert_legacy([rec("7", [com("Un")])])[1][0].comment_id)
        self.assertNotEqual(a, convert_legacy([rec("7", [com("Deux")])])[1][0].comment_id)


if __name__ == "__main__":
    unittest.main()
