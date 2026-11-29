import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from fasopulse_collector.fetch import (USER_AGENT, FetchError, HtmlStore, PoliteFetcher, Queue, Response,
                                       StopCollection)


class FakeClock:
    def __init__(self):
        self.t = 100.0
        self.sleeps = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(round(s, 3))
        self.t += s


def fetcher(responses, clock=None, **kw):
    clock = clock or FakeClock()
    seen = []

    def transport(url, headers, timeout):
        seen.append((url, headers))
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    f = PoliteFetcher(transport=transport, clock=clock, sleep=clock.sleep, **kw)
    return f, seen, clock


class FetcherTests(unittest.TestCase):
    def test_interval_and_headers(self):
        f, seen, clock = fetcher([Response(200, "a", "u1"), Response(200, "b", "u2")])
        self.assertEqual(f.get_text("u1"), "a")
        clock.t += 1.0  # 1 s de traitement
        self.assertEqual(f.get_text("u2"), "b")
        self.assertEqual(clock.sleeps, [2.0])
        self.assertEqual(seen[0][1]["User-Agent"], USER_AGENT)
        self.assertNotIn("Cookie", seen[0][1])
        self.assertEqual(f.requests, 2)

    def test_min_interval_enforced(self):
        with self.assertRaises(ValueError):
            PoliteFetcher(min_interval=1.0)

    def test_blocking_statuses_stop(self):
        for status in (401, 403, 429, 503):
            f, _, _ = fetcher([Response(status, "", "u")])
            with self.assertRaises(StopCollection):
                f.get("u")

    def test_captcha_stops(self):
        f, _, _ = fetcher([Response(200, "<div class='g-recaptcha'>Captcha</div>", "u")])
        with self.assertRaises(StopCollection):
            f.get("u")

    def test_robots_meta_is_not_a_block(self):
        f, _, _ = fetcher([Response(200, '<meta name="robots" content="index">', "u")])
        self.assertIsNotNone(f.get("u"))

    def test_404_and_errors(self):
        f, _, _ = fetcher([Response(404, "", "u"), Response(500, "", "u"), OSError("réseau")])
        self.assertIsNone(f.get("u"))
        with self.assertRaises(FetchError):
            f.get("u")
        with self.assertRaises(FetchError):
            f.get("u")
        self.assertEqual(f.requests, 3)


class StoreQueueTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_store(self):
        store = HtmlStore(self.root)
        when = datetime(2026, 10, 27, 12, 0, tzinfo=timezone.utc)
        self.assertFalse(store.has("5"))
        store.save("5", "<html>é</html>", "https://lefaso.net/spip.php?article5", when)
        store.save("12", "<html></html>", "u", when)
        self.assertTrue(store.has("5"))
        self.assertEqual(store.load("5"), ("<html>é</html>", when))
        self.assertEqual(store.ids(), ["5", "12"])
        self.assertEqual(list(store.html_dir.glob("*.part")), [])  # aucun fichier temporaire laissé
        (store.html_dir / "article9.html.part").write_text("<html>tronq", encoding="utf-8")  # coupure simulée
        self.assertFalse(store.has("9"))
        store.mark_missing("7")
        self.assertTrue(store.is_missing("7"))
        self.assertFalse(store.has("7"))
        self.assertEqual(store.ids(), ["5", "12"])

    def test_queue(self):
        q = Queue(self.root / "q.jsonl")
        self.assertEqual(q.add(["1", "2"], "rubrique4"), 2)
        self.assertEqual(q.add(["2", "3"], "rss"), 1)
        self.assertEqual(q.load(), {"1": "rubrique4", "2": "rubrique4", "3": "rss"})
        q.add(["4"], "rubrique2", {"4": 31})
        self.assertIn('"listed_comments": 31', q.path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
