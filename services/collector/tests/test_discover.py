import unittest
from datetime import datetime, timezone

from fasopulse_collector.discover import ListingCrawler, parse_listing, parse_rss, parse_rubrics, rubric_url

from . import fixtures as fx


class ParseTests(unittest.TestCase):
    def test_rubrics(self):
        html = ('<a href="spip.php?rubrique17">A propos</a><a href="spip.php?rubrique17">Publicité</a>'
                '<a href="spip.php?rubrique17">A propos</a><a href="spip.php?rubrique4">Société</a>'
                '<a href="spip.php?rubrique4&debut_articles=10">2</a><a href="spip.php?rubrique9"> </a>')
        self.assertEqual(parse_rubrics(html), {"4": "Société", "17": "A propos"})
        dated = '<a href="spip.php?rubrique48">Documents 2025-09-03 12:20:24</a><a href="spip.php?rubrique5">Sport</a>'
        self.assertEqual(parse_rubrics(dated), {"5": "Sport", "48": "Documents"})

    def test_listing(self):
        page = parse_listing(fx.listing("4", ["1", "2", "2"], next_offsets=(10, 20), subrubrics=("411",)), "4")
        self.assertEqual(page.article_ids, ["1", "2"])  # encadré et menu ignorés
        self.assertEqual(page.page_urls, [
            "https://lefaso.net/spip.php?rubrique4&debut_articles=10",
            "https://lefaso.net/spip.php?rubrique4&debut_articles=20",
        ])
        self.assertEqual(page.rubric_ids, ["2", "411"])
        self.assertEqual(parse_listing(fx.listing("4", [], next_offsets=(0,)), "4").page_urls, [])

    def test_comment_counts(self):
        page = parse_listing(fx.listing("4", ["1", "2", "3"], counts={"1": 0, "2": 17}), "4")
        self.assertEqual(page.comment_counts, {"1": 0, "2": 17})

    def test_fallback_without_h3(self):
        html = '<div class="left_events"><a href="spip.php?article9">x</a></div><a href="spip.php?article5">y</a>'
        self.assertEqual(parse_listing(html, "4").article_ids, ["5"])

    def test_forum_links_are_not_articles(self):
        html = '<a href="spip.php?page=forum-reponse&id_article=5&id_forum=7">Répondre</a>'
        self.assertEqual(parse_listing(html, "4").article_ids, [])

    def test_rss(self):
        items = parse_rss(fx.RSS)
        self.assertEqual([i.article_id for i in items], ["900010", "900011"])
        self.assertEqual(items[0].published_at, datetime(2026, 10, 24, 12, 25, 40, tzinfo=timezone.utc))
        self.assertIsNone(items[1].published_at)


class CrawlerTests(unittest.TestCase):
    def setUp(self):
        base = rubric_url("4")
        self.pages = {
            base: fx.listing("4", ["1", "2", "3"], next_offsets=(3,)),
            base + "&debut_articles=3": fx.listing("4", ["4", "5", "6"], next_offsets=(0, 6)),
            base + "&debut_articles=6": fx.listing("4", ["7"]),
        }
        self.calls = []

    def fetch(self, url):
        self.calls.append(url)
        return self.pages.get(url)

    def test_follows_pagination_until_quota(self):
        found, pages, _ = ListingCrawler("4", quota=5).run(self.fetch)
        self.assertEqual(found, ["1", "2", "3", "4", "5"])
        self.assertEqual(pages, 2)

    def test_pages_in_offset_order(self):
        base = rubric_url("4")
        self.pages[base] = fx.listing("4", ["1"], next_offsets=(3, 9000))  # la dernière page est citée d'emblée
        ListingCrawler("4", quota=50).run(self.fetch)
        self.assertEqual(self.calls, [base, base + "&debut_articles=3", base + "&debut_articles=6",
                                      base + "&debut_articles=9000"])

    def test_skips_already_queued_and_stops_at_end(self):
        found, pages, _ = ListingCrawler("4", quota=50, already={"2"}).run(self.fetch)
        self.assertEqual(found, ["1", "3", "4", "5", "6", "7"])
        self.assertEqual(pages, 3)
        self.assertEqual(len(self.calls), len(set(self.calls)))  # aucune page lue deux fois

    def test_min_comments(self):
        base = rubric_url("4")
        self.pages = {
            base: fx.listing("4", ["1", "2", "3"], next_offsets=(3,), counts={"1": 0, "2": 5, "3": 1}),
            base + "&debut_articles=3": fx.listing("4", ["4", "5"], counts={"4": 12}),  # 5 : compteur inconnu
        }
        crawler = ListingCrawler("4", quota=10, min_comments=2)
        found, pages, _ = crawler.run(self.fetch)
        self.assertEqual(found, ["2", "4", "5"])
        self.assertEqual(crawler.counts, {"1": 0, "2": 5, "3": 1, "4": 12})
        self.assertEqual(pages, 2)

    def test_max_pages(self):
        _, pages, _ = ListingCrawler("4", quota=50, max_pages=1).run(self.fetch)
        self.assertEqual(pages, 1)


if __name__ == "__main__":
    unittest.main()
