import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fasopulse_common import Comment, write_jsonl
from fasopulse_annotation.corpus import CorpusError, load_corpora
from fasopulse_annotation.plan import PlanConfig, build_plan, load_plan, plan_to_json, write_plan
from fasopulse_annotation.stats import compute_stats
from fasopulse_annotation.store import AnnotationStore

from .fixtures import make_corpus

CFG = PlanConfig(n_test=1, test_min_comments=4, test_comments=100, train_comments=100, train_min_comments=1)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.src = make_corpus(self.tmp)
        self.corpus = load_corpora([self.src])

    def tearDown(self):
        self._tmp.cleanup()


class CorpusTests(Base):
    def test_refuses_raw_authors(self):
        raw = self.tmp / "raw"
        write_jsonl(raw / "posts.jsonl", [self.corpus.posts["lefaso:1"]])
        write_jsonl(raw / "comments.jsonl", [Comment("lefaso:1:1", "lefaso:1", "x", depth=0, author="Jean Fictif")])
        with self.assertRaisesRegex(CorpusError, "non pseudonymisé"):
            load_corpora([raw])

    def test_windows_separators(self):
        import os
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)
        self.assertEqual(len(load_corpora(["anon"]).posts), 5)
        sub = self.tmp / "data" / "anonymized"
        sub.mkdir(parents=True)
        make_corpus(sub, "c2")
        self.assertEqual(len(load_corpora(["data\\anonymized\\c2"]).posts), 5)
        os.chdir(cwd)  # avant tearDown : Windows refuse de supprimer le dossier courant

    def test_first_source_wins(self):
        other = make_corpus(self.tmp, "autre")
        c = load_corpora([self.src, other])
        self.assertEqual(c.origin["lefaso:1"], "anon")
        self.assertEqual(len(c.posts), 5)


class PlanTests(Base):
    def test_test_then_train(self):
        items = build_plan(self.corpus, CFG)
        self.assertEqual([(i.post_id, i.split) for i in items if i.split == "test"], [("lefaso:1", "test")])
        train = [i.post_id for i in items if i.split == "train"]
        self.assertEqual(sorted(train), ["lefaso:2", "lefaso:3", "lefaso:4"])  # pas d'article sans commentaire
        self.assertNotIn("lefaso:1", train)  # pas de fuite test → train

    def test_train_size_bounds(self):
        cfg = PlanConfig(n_test=1, test_min_comments=4, train_comments=100, train_min_comments=2, train_max_comments=4)
        train = [i.post_id for i in build_plan(self.corpus, cfg) if i.split == "train"]
        self.assertEqual(train, ["lefaso:4"])  # lefaso:2 (5 comm.) trop grand, lefaso:3 (1) trop petit

    def test_reproducible(self):
        self.assertEqual(build_plan(self.corpus, CFG), build_plan(self.corpus, CFG))

    def test_section_cap_and_budget(self):
        cfg = PlanConfig(n_test=5, test_min_comments=4, test_comments=4, train_comments=1, train_min_comments=1)
        items = build_plan(self.corpus, cfg)
        self.assertEqual(len([i for i in items if i.split == "test"]), 1)  # budget de 4 commentaires atteint
        self.assertEqual(len([i for i in items if i.split == "train"]), 1)

    def test_frozen(self):
        items = build_plan(self.corpus, CFG)
        path = self.tmp / "ann" / "plan.json"
        write_plan(path, items, CFG, [str(self.src)])
        with self.assertRaises(FileExistsError):
            write_plan(path, items, CFG, [str(self.src)])
        self.assertEqual(load_plan(json.loads(path.read_text(encoding="utf-8"))), items)


class ExtendTests(Base):
    def test_extend_adds_dense_train_articles_only(self):
        from fasopulse_annotation.plan import ExtendConfig, extend_plan, write_extension
        base = PlanConfig(n_test=1, test_min_comments=4, train_comments=100, train_min_comments=1, train_max_comments=2)
        items = build_plan(self.corpus, base)  # entraînement de base : petits articles seulement
        self.assertNotIn("lefaso:2", {i.post_id for i in items})
        path = self.tmp / "ann" / "plan.json"
        write_plan(path, items, base, [str(self.src)])
        cfg = ExtendConfig(min_comments=3, max_comments=10, comments=100)
        added = extend_plan(self.corpus, items, cfg)
        self.assertEqual([i.post_id for i in added], ["lefaso:2"])  # l'article dense restant
        self.assertTrue(all(i.split == "train" for i in added))
        self.assertFalse({i.post_id for i in added} & {i.post_id for i in items})  # jamais un article déjà planifié
        data = write_extension(path, added, cfg)
        reloaded = load_plan(json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(reloaded[: len(items)], items)  # test et entraînement existants intacts
        self.assertEqual(len(data["extensions"]), 1)
        with self.assertRaises(ValueError):
            write_extension(path, added, cfg)  # pas deux fois les mêmes

    def test_extend_never_takes_test_articles(self):
        from fasopulse_annotation.plan import ExtendConfig, extend_plan
        items = build_plan(self.corpus, CFG)
        test_ids = {i.post_id for i in items if i.split == "test"}
        added = extend_plan(self.corpus, [i for i in items if i.split == "test"], ExtendConfig(min_comments=1, comments=1000))
        self.assertFalse({i.post_id for i in added} & test_ids)


class StoreStatsTests(Base):
    def test_last_line_wins_and_resume(self):
        store = AnnotationStore(self.tmp / "ann", "A1")
        store.annotate("lefaso:1:1", "favorable")
        store.annotate("lefaso:1:1", "defavorable", ironie=True)
        store.note("lefaso:1", "  la   mesure X ")
        with (self.tmp / "ann" / "annotations.jsonl").open("a", encoding="utf-8") as fh:
            fh.write('{"comment_id": "lefaso:1:2", "annot')  # ligne tronquée (coupure)
        again = AnnotationStore(self.tmp / "ann", "A1")
        self.assertEqual(again.annotations["lefaso:1:1"].position.value, "defavorable")
        self.assertTrue(again.annotations["lefaso:1:1"].ironie)
        self.assertEqual(again.notes["lefaso:1"].target, "la mesure X")
        self.assertEqual(again.skipped_lines, 1)
        self.assertEqual(AnnotationStore(self.tmp / "ann", "A2").annotations, {})  # autre annotateur

    def test_stats(self):
        items = build_plan(self.corpus, CFG)
        store = AnnotationStore(self.tmp / "ann", "A1")
        for i, pos in [(1, "favorable"), (2, "defavorable"), (3, "neutre")]:
            store.annotate(f"lefaso:1:{i}", pos, toxique=(i == 2))
        store.note("lefaso:3", unusable=True)
        st = compute_stats(items, self.corpus, store)
        self.assertEqual(st["splits"]["test"]["annotes"], 3)
        self.assertEqual(st["splits"]["test"]["commentaires"], 4)
        self.assertEqual(st["splits"]["test"]["positions"], {"favorable": 1, "defavorable": 1, "neutre": 1, "hors_sujet": 0})
        self.assertEqual(st["splits"]["test"]["toxique"], 1)
        self.assertEqual(st["splits"]["train"]["commentaires"], 7)  # lefaso:3 inexploitable exclu
        self.assertEqual(st["splits"]["train"]["articles_finis"], 1)
        self.assertEqual(st["rythme"]["aujourd_hui"], 3)

    def test_rhythm_ignores_pauses(self):
        from fasopulse_common import Annotation
        store = AnnotationStore(self.tmp / "ann", "A1")
        t0 = datetime(2026, 10, 28, 9, 0, tzinfo=timezone.utc)
        store.history = [Annotation("x", "A1", "neutre", annotated_at=t0 + timedelta(seconds=s)) for s in (0, 20, 50, 3000)]
        st = compute_stats([], self.corpus, store, now=t0 + timedelta(hours=1))
        self.assertEqual(st["rythme"]["secondes_par_commentaire"], 25.0)  # 20 et 30 s ; la pause de 49 min est ignorée


if __name__ == "__main__":
    unittest.main()
