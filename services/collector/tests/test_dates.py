import unittest
from datetime import datetime, timezone

from fasopulse_collector.dates import parse_article_date, parse_comment_date

UTC = timezone.utc
REF = datetime(2026, 10, 27, 12, 0, tzinfo=UTC)


class CommentDateTests(unittest.TestCase):
    def test_with_year(self):
        self.assertEqual(parse_comment_date("18 novembre 2025\xa011:59", REF), datetime(2025, 11, 18, 11, 59, tzinfo=UTC))
        self.assertEqual(parse_comment_date("1er mars 2015 16:32", REF), datetime(2015, 3, 1, 16, 32, tzinfo=UTC))
        self.assertEqual(parse_comment_date("26 Août 2015\xa016:35", REF), datetime(2015, 8, 26, 16, 35, tzinfo=UTC))

    def test_year_omitted(self):
        self.assertEqual(parse_comment_date("17 octobre\xa020:13", REF), datetime(2026, 10, 17, 20, 13, tzinfo=UTC))
        # « 30 décembre » vu le 27 octobre 2026 : forcément décembre 2025
        self.assertEqual(parse_comment_date("30 décembre 08:00", REF), datetime(2025, 12, 30, 8, 0, tzinfo=UTC))
        # lendemain toléré (décalage d'horloge)
        self.assertEqual(parse_comment_date("28 octobre 01:00", REF).year, 2026)

    def test_naive_reference(self):
        self.assertEqual(parse_comment_date("17 octobre 20:13", datetime(2026, 10, 27)).year, 2026)

    def test_unreadable(self):
        for raw in ["", "hier", "18 brumaire 2025 11:59", "31 février 2025 10:00", "2 j"]:
            self.assertIsNone(parse_comment_date(raw, REF), raw)


class ArticleDateTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_article_date("Publié le mardi 18 novembre 2025 à 23h15min PARTAGER :"),
                         datetime(2025, 11, 18, 23, 15, tzinfo=UTC))
        self.assertEqual(parse_article_date("Publié le\xa0jeudi 1er mai 2014 à 05h30min"),
                         datetime(2014, 5, 1, 5, 30, tzinfo=UTC))
        self.assertEqual(parse_article_date("Publié le 3 juin 2020"), datetime(2020, 6, 3, tzinfo=UTC))

    def test_missing(self):
        self.assertIsNone(parse_article_date("Mis en ligne hier"))


if __name__ == "__main__":
    unittest.main()
