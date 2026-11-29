import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from fasopulse_common import Comment, Post, read_jsonl
from fasopulse_collector import cli
from fasopulse_collector.discover import rubric_url
from fasopulse_collector.parser import article_url

from . import fixtures as fx


class FakeFetcher:
    def __init__(self, pages):
        self.pages, self.requests = pages, 0

    def get(self, url):
        self.requests += 1
        from fasopulse_collector.fetch import Response
        text = self.pages.get(url)
        return None if text is None else Response(200, text, url)

    def get_text(self, url):
        r = self.get(url)
        return None if r is None else r.text


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "lefaso"
        self.root.mkdir()
        (self.root / "rubrics.json").write_text(json.dumps({"4": "Société", "17": "A propos"}), encoding="utf-8")
        forum = fx.thread("1", "Un", replies=[("2", "Deux")])
        self.pages = {
            rubric_url("4"): fx.listing("4", ["900001", "900002"], sidebar=()),
            article_url("900001"): fx.page("900001", forum_html=forum, count=2),
            # 900002 : 404
        }

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, *argv):
        args = cli.build_parser().parse_args(["--root", str(self.root), *argv])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            return args, out

    def test_crawl(self):
        fake = FakeFetcher(self.pages)
        args, out = self.run_cli("crawl", "--per-rubric", "10", "--out", str(self.root / "out"))
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli._discover(args, fake), 0)
            cli._fetch(args, fake)
            cli.cmd_parse(args)
        posts = read_jsonl(self.root / "out" / "posts.jsonl", Post)
        comments = read_jsonl(self.root / "out" / "comments.jsonl", Comment)
        self.assertEqual([p.post_id for p in posts], ["lefaso:900001"])
        self.assertEqual([c.depth for c in comments], [0, 1])
        report = json.loads((self.root / "out" / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["rubriques"], {"4 Actualités > Société": {"articles": 1, "commentaires": 2}})
        # rubrique de service 17 exclue de « all » : 1 page de rubrique + 2 articles
        self.assertEqual(fake.requests, 3)
        text = out.getvalue()
        self.assertIn("1 téléchargés, 1 absents (404)", text)
        self.assertNotIn("Lecteur Fictif", text)

    def test_resume(self):
        fake = FakeFetcher(self.pages)
        args, out = self.run_cli("crawl", "--per-rubric", "10")
        with contextlib.redirect_stdout(out):
            cli._discover(args, fake)
            cli._fetch(args, fake)
            before = fake.requests
            cli._discover(args, fake)  # quota déjà atteint : aucune requête
            cli._fetch(args, fake)     # 900001 en cache, 900002 marqué 404 : rien à télécharger
        self.assertEqual(fake.requests - before, 1)  # relecture de la page de rubrique seulement

    def test_tolerant_fetch(self):
        from fasopulse_collector.fetch import FetchError, StopCollection

        class Flaky:
            def __init__(self, fails):
                self.fails = fails

            def get_text(self, url):
                if self.fails:
                    self.fails -= 1
                    raise FetchError("ConnectionError sur " + url)
                return "ok"

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            get = cli.TolerantFetch(Flaky(2), limit=3)
            self.assertIsNone(get("u"))
            self.assertIsNone(get("u"))
            self.assertEqual(get("u"), "ok")
            self.assertEqual(get.errors, 2)
            with self.assertRaises(StopCollection):
                bad = cli.TolerantFetch(Flaky(10), limit=3)
                for _ in range(3):
                    bad("u")

    def test_interval_guard(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli.main(["--interval", "1", "rss"]), 2)


if __name__ == "__main__":
    unittest.main()
