import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from fasopulse_annotation.corpus import load_corpora
from fasopulse_annotation.plan import PlanConfig, build_plan
from fasopulse_annotation.server import App, serve
from fasopulse_annotation.store import AnnotationStore

from .fixtures import make_corpus


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        corpus = load_corpora([make_corpus(tmp)])
        plan = build_plan(corpus, PlanConfig(n_test=1, test_min_comments=4))
        cls.store = AnnotationStore(tmp / "ann", "A1")
        cls.server = serve(App(plan, corpus, cls.store), port=0)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as r:
            return r.status, r.headers, r.read()

    def post(self, path, data, ctype="application/json"):
        req = urllib.request.Request(self.base + path, json.dumps(data).encode(), {"Content-Type": ctype})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_page_and_headers(self):
        status, headers, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"FasoPulse", body)
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertEqual(self.get("/static/app.js")[0], 200)

    def test_no_path_traversal(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.get("/static/../server.py")

    def test_flow(self):
        state = json.loads(self.get("/api/state")[2])
        self.assertEqual(state["articles"][0]["split"], "test")
        art = json.loads(self.get(f"/api/article?i={state['resume']}")[2])
        reply = art["comments"][1]
        self.assertEqual(reply["parent"]["text"], "<b>Racine</b> un")  # texte brut, affiché via textContent
        self.assertEqual(self.post("/api/annotate", {"comment_id": "lefaso:1:1", "position": "neutre", "ironie": True})[0], 200)
        self.assertEqual(self.store.annotations["lefaso:1:1"].position.value, "neutre")
        self.assertEqual(self.post("/api/note", {"post_id": "lefaso:1", "target": "la mesure"})[0], 200)
        art = json.loads(self.get(f"/api/article?i={state['resume']}")[2])
        self.assertEqual(art["comments"][0]["annotation"], {"position": "neutre", "ironie": True, "toxique": False})
        self.assertEqual(art["note"]["target"], "la mesure")
        stats = json.loads(self.get("/api/stats")[2])
        self.assertEqual(stats["splits"]["test"]["annotes"], 1)

    def test_rejects(self):
        self.assertEqual(self.post("/api/annotate", {"comment_id": "inconnu", "position": "neutre"})[0], 404)
        self.assertEqual(self.post("/api/annotate", {"comment_id": "lefaso:1:2", "position": "positif"})[0], 400)
        self.assertEqual(self.post("/api/note", {"post_id": "lefaso:5"})[0], 404)  # hors plan (sans commentaire)
        self.assertEqual(self.post("/api/annotate", {"comment_id": "lefaso:1:2"}, ctype="text/plain")[0], 415)
        with self.assertRaises(urllib.error.HTTPError):
            self.get("/api/article?i=99")

    def test_localhost_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
