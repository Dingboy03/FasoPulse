"""Tests de T1 — préparation des données (`fasopulse_training.data`).

Aucun torch, aucun accès réseau, uniquement les fixtures inventées de
``tests/fixtures.py``. Vérifie le cahier des charges §4 du README.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fasopulse_common import POSITIONS

from fasopulse_training import data
from fasopulse_training.cli import main as cli_main
from fasopulse_training.data import (
    LABELS,
    Example,
    class_weights,
    describe,
    load_examples,
    split_train_val,
    subsample_articles,
)

from .fixtures import (
    SOURCE,
    Dataset,
    annotation,
    article_note,
    comment,
    default_dataset,
    many_articles,
    plan_item,
    post,
    rewrite_plan_sources,
    write_dataset,
)

FAVORABLE, DEFAVORABLE, NEUTRE, HORS_SUJET = (LABELS.index(name) for name in LABELS)


def make_example(label: int, comment_id: str = "c", post_id: str = "p") -> Example:
    return Example(
        comment_id=comment_id,
        post_id=post_id,
        section=None,
        context="contexte fictif",
        target="cible fictive",
        label=label,
        ironie=False,
        toxique=False,
    )


def ids(examples: list[Example]) -> set[str]:
    return {example.comment_id for example in examples}


class DataLayoutTest(unittest.TestCase):
    """Forme publique du module : labels, dataclass, absence de torch."""

    def test_labels_order(self):
        self.assertEqual(LABELS, ("favorable", "defavorable", "neutre", "hors_sujet"))
        # R3 : dérivé du schéma gelé, l'ordre ne peut pas diverger.
        self.assertEqual(LABELS, tuple(position.value for position in POSITIONS))
        self.assertIsInstance(LABELS, tuple)

    def test_example_fields_and_frozen(self):
        names = [field.name for field in dataclasses.fields(Example)]
        self.assertEqual(
            names,
            ["comment_id", "post_id", "section", "context", "target",
             "label", "ironie", "toxique"],
        )
        example = make_example(0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            example.label = 2  # type: ignore[misc]

    def test_importing_data_does_not_load_torch(self):
        # T1 doit rester testable sans GPU : aucun import lourd au chargement.
        self.assertIn("fasopulse_training.data", sys.modules)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_modules_import_with_torch_blocked(self):
        """Simule une machine sans torch : les modules de T1 doivent s'importer."""
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['transformers'] = None\n"
            "import fasopulse_training, fasopulse_training.data, fasopulse_training.cli\n"
            "print('ok')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)


class LoadExamplesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_v1_counts_context_and_target(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        examples = load_examples(annotation_dir)

        self.assertEqual(set(examples), {"train", "test"})
        self.assertEqual(len(examples["train"]), 7)
        self.assertEqual(len(examples["test"]), 3)

        by_id = {example.comment_id: example for example in examples["train"]}
        example = by_id["lefaso:2:c4"]
        self.assertEqual(example.post_id, "lefaso:2")
        self.assertEqual(example.section, "4")
        self.assertEqual(example.context, "Article fictif B")
        self.assertEqual(example.target, "Reponse fictive au commentaire precedent.")
        self.assertEqual(example.label, FAVORABLE)
        self.assertFalse(example.ironie)
        self.assertFalse(example.toxique)

    def test_separator_is_used_for_context(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        examples = load_examples(annotation_dir, version="v2", sep=" ‖ ")
        by_id = {example.comment_id: example for example in examples["train"]}
        self.assertEqual(by_id["lefaso:2:c4"].context,
                         "Article fictif B ‖ Commentaire fictif neutre.")

    def test_plan_drives_the_split(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        examples = load_examples(annotation_dir)
        self.assertEqual({e.post_id for e in examples["test"]},
                         {"lefaso:5", "lefaso:6", "lefaso:7"})
        self.assertEqual({e.post_id for e in examples["train"]},
                         {"lefaso:1", "lefaso:2", "lefaso:3", "lefaso:4"})

    def test_last_annotation_wins(self):
        dataset = default_dataset()
        # Même couple (commentaire, annotateur) : la seconde ligne doit gagner.
        dataset.annotations.append(annotation("lefaso:1:c1", "A1", "defavorable"))
        annotation_dir = write_dataset(self.root, dataset)

        # Chemin par défaut (annotator=None), le cas principal de la spec.
        default = load_examples(annotation_dir)
        by_id = {example.comment_id: example for example in default["train"]}
        self.assertEqual(by_id["lefaso:1:c1"].label, DEFAVORABLE)

        # Chemin filtré sur l'annotateur.
        filtered = load_examples(annotation_dir, annotator="A1")
        by_id = {example.comment_id: example for example in filtered["train"]}
        self.assertEqual(by_id["lefaso:1:c1"].label, DEFAVORABLE)

    def test_multi_annotator_keeps_only_agreements(self):
        dataset = default_dataset()
        # Un seul annotateur signale la toxicité ; l'autre, l'ironie : en accord,
        # les deux indicateurs sont cumulés (OU), chacun venant d'un annotateur.
        for item in dataset.annotations:
            if item["comment_id"] == "lefaso:1:c1":
                item["toxique"] = True
        dataset.annotations += [
            annotation("lefaso:1:c1", "A2", "favorable", ironie=True),  # accord
            annotation("lefaso:1:c2", "A2", "neutre"),                  # désaccord
        ]
        annotation_dir = write_dataset(self.root, dataset)

        examples = load_examples(annotation_dir)  # annotator=None
        kept = ids(examples["train"])
        self.assertIn("lefaso:1:c1", kept)
        self.assertNotIn("lefaso:1:c2", kept)
        self.assertEqual(describe(examples)["excluded"]["disagreements"], 1)

        by_id = {example.comment_id: example for example in examples["train"]}
        self.assertTrue(by_id["lefaso:1:c1"].ironie)    # cumulés (OU)…
        self.assertTrue(by_id["lefaso:1:c1"].toxique)   # …dans les deux sens

        # Avec un annotateur explicite, ses lignes sont retenues telles quelles.
        only_a2 = load_examples(annotation_dir, annotator="A2")
        self.assertEqual(ids(only_a2["train"]), {"lefaso:1:c1", "lefaso:1:c2"})
        self.assertEqual(len(only_a2["test"]), 0)
        a2_by_id = {example.comment_id: example for example in only_a2["train"]}
        self.assertTrue(a2_by_id["lefaso:1:c1"].ironie)     # pas de cumul ici
        self.assertFalse(a2_by_id["lefaso:1:c1"].toxique)

        only_a1 = load_examples(annotation_dir, annotator="A1")
        a1_by_id = {example.comment_id: example for example in only_a1["train"]}
        self.assertTrue(a1_by_id["lefaso:1:c1"].toxique)    # pas de cumul ici
        self.assertFalse(a1_by_id["lefaso:1:c1"].ironie)

    def test_unusable_article_is_excluded(self):
        dataset = default_dataset()
        dataset.articles = [article_note("lefaso:2", unusable=True)]
        annotation_dir = write_dataset(self.root, dataset)

        examples = load_examples(annotation_dir)
        self.assertNotIn("lefaso:2", {e.post_id for e in examples["train"]})
        self.assertEqual(len(examples["train"]), 5)
        self.assertEqual(describe(examples)["excluded"]["unusable_posts"], 1)

    def test_unusable_note_follows_last_line(self):
        dataset = default_dataset()
        # Corrigé plus tard : la dernière note du même annotateur dit « exploitable ».
        dataset.articles = [
            article_note("lefaso:2", unusable=True),
            article_note("lefaso:2", unusable=False),
        ]
        annotation_dir = write_dataset(self.root, dataset)
        examples = load_examples(annotation_dir)
        self.assertIn("lefaso:2", {e.post_id for e in examples["train"]})

    def test_unusable_count_ignores_notes_outside_plan(self):
        dataset = default_dataset()
        dataset.articles = [
            article_note("lefaso:2", unusable=True),   # dans le plan → exclu
            article_note("lefaso:99", unusable=True),  # article inconnu → ignoré
        ]
        annotation_dir = write_dataset(self.root, dataset)
        examples = load_examples(annotation_dir)
        self.assertNotIn("lefaso:2", {e.post_id for e in examples["train"]})
        self.assertEqual(describe(examples)["excluded"]["unusable_posts"], 1)

    def test_conflicting_article_notes_stay_conservative(self):
        # Comportement figé : dernière note PAR annotateur, puis un seul true exclut.
        dataset = default_dataset()
        dataset.articles = [
            article_note("lefaso:2", unusable=True, annotator="A1"),
            article_note("lefaso:2", unusable=False, annotator="A2"),
        ]
        annotation_dir = write_dataset(self.root, dataset)
        examples = load_examples(annotation_dir)
        self.assertNotIn("lefaso:2", {e.post_id for e in examples["train"]})
        self.assertEqual(describe(examples)["excluded"]["unusable_posts"], 1)

        # Ordre inverse (A2 false puis A1 true) : même verdict.
        dataset.articles.reverse()
        annotation_dir = write_dataset(self.root, dataset)
        examples = load_examples(annotation_dir)
        self.assertNotIn("lefaso:2", {e.post_id for e in examples["train"]})

    def test_v2_excludes_flat_posts_and_counts_them(self):
        annotation_dir = write_dataset(self.root, default_dataset())

        v1 = load_examples(annotation_dir, version="v1")
        self.assertIn("lefaso:3:c5", ids(v1["train"]))
        self.assertEqual(len(v1["train"]), 7)

        v2 = load_examples(annotation_dir, version="v2")
        self.assertNotIn("lefaso:3:c5", ids(v2["train"]))
        self.assertNotIn("lefaso:3:c6", ids(v2["train"]))
        self.assertEqual(len(v2["train"]), 5)

        excluded = describe(v2)["excluded"]
        self.assertEqual(excluded["flat_posts"], 1)
        self.assertEqual(excluded["flat_comments"], 2)

    def test_v2_uses_parent_text_as_context(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        examples = load_examples(annotation_dir, version="v2")
        by_id = {example.comment_id: example for example in examples["train"]}
        self.assertEqual(by_id["lefaso:2:c4"].context,
                         "Article fictif B | Commentaire fictif neutre.")
        # Une racine d'un fil imbriqué n'a que le titre.
        self.assertEqual(by_id["lefaso:2:c3"].context, "Article fictif B")

    def test_v2_counts_flat_post_without_annotated_comments(self):
        # Un post plat est écarté EN BLOC, même si aucun de ses commentaires n'est annoté.
        dataset = Dataset(
            posts=[
                post("lefaso:1", "Article fictif plat", "4", hierarchy="flat"),
                post("lefaso:2", "Article fictif normal", "5"),
            ],
            comments=[
                comment("lefaso:1:c1", "lefaso:1", "Commentaire fictif non annote."),
                comment("lefaso:1:c1b", "lefaso:1", "Autre commentaire fictif non annote."),
                comment("lefaso:2:c2", "lefaso:2", "Commentaire fictif annote."),
            ],
            plan=[
                plan_item("lefaso:1", "train", "4"),
                plan_item("lefaso:2", "train", "5"),
            ],
            annotations=[annotation("lefaso:2:c2", "A1", "neutre")],
        )
        annotation_dir = write_dataset(self.root, dataset)
        examples = load_examples(annotation_dir, version="v2")

        self.assertEqual([e.comment_id for e in examples["train"]], ["lefaso:2:c2"])
        excluded = describe(examples)["excluded"]
        self.assertEqual(excluded["flat_posts"], 1)
        self.assertEqual(excluded["flat_comments"], 0)
        self.assertEqual(excluded["comments_without_annotation"], 2)

    def test_target_and_context_are_normalized(self):
        dataset = Dataset(
            posts=[post("lefaso:1", "Titre   fictif\navec  retours", "4")],
            comments=[comment("lefaso:1:c1", "lefaso:1", "Texte\t fictif\n  avec   espaces.")],
            plan=[plan_item("lefaso:1", "train", "4")],
            annotations=[annotation("lefaso:1:c1", "A1", "neutre")],
        )
        annotation_dir = write_dataset(self.root, dataset)
        example = load_examples(annotation_dir)["train"][0]

        # Normalisation faite par fasopulse_common.build_input : espaces uniques,
        # retours à la ligne et tabulations réduits à une espace.
        self.assertEqual(example.context, "Titre fictif avec retours")
        self.assertEqual(example.target, "Texte fictif avec espaces.")

    def test_multi_corpus_first_source_wins(self):
        posts_a = [post("lefaso:1", "Titre fictif A", "4")]
        comments_a = [comment("lefaso:1:c1", "lefaso:1", "Commentaire fictif A.")]
        posts_b = [
            post("lefaso:1", "Titre fictif B", "4"),  # doublon : le premier dossier gagne
            post("lefaso:2", "Titre fictif C", "5"),
        ]
        comments_b = [
            comment("lefaso:1:c1", "lefaso:1", "Commentaire fictif B."),
            comment("lefaso:2:c2", "lefaso:2", "Commentaire fictif C."),
        ]
        dataset = Dataset(
            posts=posts_a + posts_b,
            comments=comments_a + comments_b,
            plan=[
                plan_item("lefaso:1", "train", "4", corpus="corpus_a"),
                plan_item("lefaso:2", "train", "5", corpus="corpus_b"),
            ],
            annotations=[
                annotation("lefaso:1:c1", "A1", "favorable"),
                annotation("lefaso:2:c2", "A1", "neutre"),
            ],
            sources=["corpus_a", "corpus_b"],
            corpus_content={
                "corpus_a": (posts_a, comments_a),
                "corpus_b": (posts_b, comments_b),
            },
        )
        annotation_dir = write_dataset(self.root, dataset)
        examples = load_examples(annotation_dir)
        by_id = {example.comment_id: example for example in examples["train"]}

        self.assertIn("lefaso:1:c1", by_id)
        self.assertEqual(by_id["lefaso:1:c1"].context, "Titre fictif A")
        self.assertEqual(by_id["lefaso:1:c1"].target, "Commentaire fictif A.")
        self.assertIn("lefaso:2:c2", by_id)

    def test_load_examples_does_not_import_torch(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        load_examples(annotation_dir, version="v2")  # chemin complet, imports paresseux compris
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_missing_plan_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_examples(self.root / "annotation")

    def test_unknown_version_raises(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        with self.assertRaises(ValueError):
            load_examples(annotation_dir, version="v3")


class CorpusResolutionTest(unittest.TestCase):
    """R1 — ordre de résolution des ``sources`` de ``plan.json``.

    L'outil d'annotation écrit les sources **telles que tapées** (nom simple ou
    chemin relatif à la racine du dépôt) : on prouve les trois formes et l'ordre
    (absolu → relatif au cwd → ``<parent>/anonymized/<nom>``). Chaque forme est
    éprouvée avec ``os.chdir`` vers un dossier temporaire : la résolution ne
    doit jamais dépendre du dépôt réel.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        # Le cwd est global : toujours restauré, même si le test échoue.
        self.addCleanup(os.chdir, os.getcwd())

    def test_absolute_source(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        corpus = (self.root / "anonymized" / SOURCE).resolve()
        rewrite_plan_sources(annotation_dir, [str(corpus)])

        os.chdir(self.root)  # le cwd ne doit pas entrer en compte pour un absolu
        examples = load_examples(annotation_dir)
        self.assertEqual(len(examples["train"]), 7)
        self.assertEqual(len(examples["test"]), 3)
        self.assertEqual(data._corpus_dir(annotation_dir, str(corpus)), corpus)

    def test_absolute_source_wins_over_fallback(self):
        # Le repli pointerait sur « <parent>/anonymized/<nom> » : un corpus
        # absolu distinct doit gagner (titres différents pour le prouver).
        annotation_dir = write_dataset(self.root, default_dataset())
        ailleurs = self.root / "absolu"
        dataset = default_dataset()
        dataset.posts = [
            dict(item, title=f"Titre absolu {item['post_id']}") for item in dataset.posts
        ]
        write_dataset(ailleurs, dataset)
        corpus = (ailleurs / "anonymized" / SOURCE).resolve()
        rewrite_plan_sources(annotation_dir, [str(corpus)])

        os.chdir(self.root)
        examples = load_examples(annotation_dir)
        by_id = {example.comment_id: example for example in examples["train"]}
        self.assertEqual(by_id["lefaso:1:c1"].context, "Titre absolu lefaso:1")

    def test_missing_absolute_source_raises_explicit_error(self):
        # Un absolu est utilisé TEL QUEL : s'il manque, l'erreur cite le dossier
        # (aucun repli silencieux, aucun texte de commentaire dans le message).
        annotation_dir = write_dataset(self.root, default_dataset())
        missing = (self.root / "absent" / SOURCE).resolve()
        rewrite_plan_sources(annotation_dir, [str(missing)])
        os.chdir(self.root)

        with self.assertRaises(FileNotFoundError) as caught:
            load_examples(annotation_dir)
        message = str(caught.exception)
        self.assertIn(str(missing), message)
        dataset = default_dataset()
        forbidden = {item["title"] for item in dataset.posts}
        forbidden |= {item["text"] for item in dataset.comments}
        for text in forbidden:
            self.assertNotIn(text, message)

    def test_relative_source_from_cwd(self):
        # Cas réel : « data/anonymized/<corpus> » tapé depuis la racine du dépôt.
        annotation_dir = write_dataset(self.root / "data", default_dataset())
        relative = f"data/anonymized/{SOURCE}"
        rewrite_plan_sources(annotation_dir, [relative])  # plan écrit par write_plan si importable

        os.chdir(self.root)
        examples = load_examples(Path("data/annotation"))

        self.assertEqual(len(examples["train"]), 7)
        self.assertEqual(len(examples["test"]), 3)
        # Ici le relatif existe depuis le cwd : l'étape 2 doit le renvoyer tel
        # quel (jamais doublé). On interroge avec un annotation_dir ABSOLU : le
        # repli produirait alors un chemin absolu (<root>/data/anonymized/<nom>),
        # donc l'égalité ci-dessous n'est vraie que si l'étape 2 existe.
        resolved = data._corpus_dir(self.root / "data" / "annotation", relative)
        self.assertEqual(resolved, Path(relative))
        self.assertFalse(resolved.is_absolute())

    def test_fallback_uses_source_name_only(self):
        # R1 : le plan garde « data/anonymized/<corpus> », mais ce chemin
        # n'existe pas depuis le cwd ; le corpus est à côté du dossier
        # d'annotation (<parent>/anonymized/<corpus>).
        annotation_dir = write_dataset(self.root, default_dataset())
        relative = f"data/anonymized/{SOURCE}"
        rewrite_plan_sources(annotation_dir, [relative])
        cwd = self.root / "ailleurs"
        cwd.mkdir()
        os.chdir(cwd)
        self.assertFalse(Path(relative).exists())  # rien depuis le cwd

        resolved = data._corpus_dir(annotation_dir, relative)
        self.assertEqual(resolved, self.root / "anonymized" / SOURCE)
        # Jamais « …/anonymized/data/anonymized/<corpus> » (symptôme R1).
        self.assertNotIn("data/anonymized/data", resolved.as_posix())
        self.assertEqual(resolved.parts.count("anonymized"), 1)

        # Et le repli charge réellement le corpus, sans le doubler.
        examples = load_examples(annotation_dir)
        self.assertEqual(len(examples["train"]), 7)
        self.assertEqual(len(examples["test"]), 3)

    def test_simple_name_falls_back_to_parent_anonymized(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        elsewhere = self.root / "ailleurs"
        elsewhere.mkdir()
        os.chdir(elsewhere)
        self.assertFalse(Path(SOURCE).exists())  # rien depuis le cwd

        examples = load_examples(annotation_dir)
        self.assertEqual(len(examples["train"]), 7)
        self.assertEqual(
            data._corpus_dir(annotation_dir, SOURCE),
            self.root / "anonymized" / SOURCE,
        )

    def test_relative_from_cwd_wins_over_fallback(self):
        # Cas R1 : les deux formes existent et désignent des dossiers
        # DIFFÉRENTS ; le relatif au cwd doit gagner.
        annotation_dir = write_dataset(self.root / "data", default_dataset())
        # Le repli serait <parent>/anonymized/<nom> : on lui donne des titres
        # reconnaissables (« Titre repli … ») pour prouver qu'il ne gagne pas.
        fallback_dataset = default_dataset()
        fallback_dataset.posts = [
            dict(item, title=f"Titre repli {item['post_id']}")
            for item in fallback_dataset.posts
        ]
        write_dataset(annotation_dir.parent, fallback_dataset)  # écrit aussi le plan
        relative = f"data/anonymized/{SOURCE}"
        rewrite_plan_sources(annotation_dir, [relative])  # après le corpus de repli
        # Depuis ce cwd, le relatif pointe sur un troisième corpus.
        cwd = self.root / "cwd"
        cwd_dataset = default_dataset()
        cwd_dataset.posts = [
            dict(item, title=f"Titre cwd {item['post_id']}") for item in cwd_dataset.posts
        ]
        write_dataset(cwd / "data", cwd_dataset)
        os.chdir(cwd)

        examples = load_examples(annotation_dir)
        by_id = {example.comment_id: example for example in examples["train"]}
        self.assertEqual(by_id["lefaso:1:c1"].context, "Titre cwd lefaso:1")
        self.assertEqual(data._corpus_dir(annotation_dir, relative), Path(relative))


class UnreadableLinesTest(unittest.TestCase):
    """R2 — lignes tronquées tolérées et comptées dans ``unreadable_lines``."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    @staticmethod
    def _append(path: Path, text: str) -> None:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(text)

    def test_truncated_annotations_line_is_ignored(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        # Coupure en pleine écriture : JSON invalide en fin de fichier.
        self._append(
            annotation_dir / "annotations.jsonl",
            '{"comment_id": "lefaso:1:c1", "annotator": "A1", "position": "neutre"',
        )

        examples = load_examples(annotation_dir)
        by_id = {example.comment_id: example for example in examples["train"]}
        self.assertEqual(len(examples["train"]), 7)          # lignes valides gardées
        self.assertEqual(by_id["lefaso:1:c1"].label, FAVORABLE)  # pas la tronquée

        excluded = describe(examples)["excluded"]
        self.assertEqual(excluded["unreadable_lines"], 1)
        self.assertEqual(excluded["unreadable_annotations"], 1)
        self.assertEqual(excluded["unreadable_articles"], 0)

    def test_truncated_articles_line_is_ignored(self):
        dataset = default_dataset()
        dataset.articles = [article_note("lefaso:2", unusable=True)]
        annotation_dir = write_dataset(self.root, dataset)
        self._append(
            annotation_dir / "articles.jsonl",
            '{"post_id": "lefaso:1", "annotator": "A1", "unus',
        )

        examples = load_examples(annotation_dir)
        train_posts = {example.post_id for example in examples["train"]}
        self.assertNotIn("lefaso:2", train_posts)  # note valide toujours appliquée
        self.assertIn("lefaso:1", train_posts)

        excluded = describe(examples)["excluded"]
        self.assertEqual(excluded["unreadable_lines"], 1)
        self.assertEqual(excluded["unreadable_articles"], 1)
        self.assertEqual(excluded["unreadable_annotations"], 0)

    def test_empty_line_is_not_unreadable_but_schema_errors_are(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        # Une ligne vide n'est pas « illisible » ; une position inconnue l'est.
        self._append(annotation_dir / "annotations.jsonl", "\n")
        self._append(
            annotation_dir / "annotations.jsonl",
            '{"comment_id": "lefaso:1:c1", "annotator": "A1", '
            '"position": "peut-etre"}\n',
        )

        examples = load_examples(annotation_dir)
        self.assertEqual(len(examples["train"]), 7)
        self.assertEqual(describe(examples)["excluded"]["unreadable_lines"], 1)

    def test_schema_error_in_articles_line_is_counted(self):
        dataset = default_dataset()
        dataset.articles = [article_note("lefaso:2", unusable=True)]
        annotation_dir = write_dataset(self.root, dataset)
        # JSON valide mais hors schéma : « annotator » manquant.
        self._append(
            annotation_dir / "articles.jsonl",
            '{"post_id": "lefaso:1", "unusable": true}\n',
        )

        examples = load_examples(annotation_dir)
        train_posts = {example.post_id for example in examples["train"]}
        self.assertIn("lefaso:1", train_posts)     # la ligne hors schéma n'exclut rien
        self.assertNotIn("lefaso:2", train_posts)  # la note valide reste appliquée

        excluded = describe(examples)["excluded"]
        self.assertEqual(excluded["unreadable_lines"], 1)
        self.assertEqual(excluded["unreadable_articles"], 1)
        self.assertEqual(excluded["unreadable_annotations"], 0)


    def test_unreadable_lines_sums_annotations_and_articles(self):
        # Une ligne illisible dans CHAQUE fichier : le total est la somme.
        dataset = default_dataset()
        dataset.articles = [article_note("lefaso:2", unusable=False)]
        annotation_dir = write_dataset(self.root, dataset)
        self._append(
            annotation_dir / "annotations.jsonl",
            '{"comment_id": "lefaso:1:c2", "annotator": "A1", "position": "neu',
        )
        self._append(
            annotation_dir / "articles.jsonl",
            '{"post_id": "lefaso:2", "annotator": "A1", "unus',
        )

        examples = load_examples(annotation_dir)
        self.assertEqual(len(examples["train"]), 7)  # lignes valides conservées
        excluded = describe(examples)["excluded"]
        self.assertEqual(excluded["unreadable_lines"], 2)
        self.assertEqual(excluded["unreadable_annotations"], 1)
        self.assertEqual(excluded["unreadable_articles"], 1)


class SplitTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _train_examples(self, dataset: Dataset | None = None) -> list[Example]:
        annotation_dir = write_dataset(self.root, dataset or many_articles())
        return load_examples(annotation_dir)["train"]

    def test_split_by_article_without_leak(self):
        examples = self._train_examples()
        train, val = split_train_val(examples, val_ratio=0.3, seed=7)

        self.assertTrue(train)
        self.assertTrue(val)
        train_articles = {example.post_id for example in train}
        val_articles = {example.post_id for example in val}
        self.assertFalse(train_articles & val_articles, "un article ne peut pas être des deux côtés")
        self.assertEqual(ids(train) | ids(val), ids(examples))
        self.assertFalse(ids(train) & ids(val))
        # Tous les commentaires d'un article restent du même côté.
        for example in examples:
            self.assertEqual(
                example.post_id in val_articles,
                example.comment_id in ids(val),
            )

    def test_split_is_reproducible(self):
        examples = self._train_examples()
        first = split_train_val(examples, val_ratio=0.3, seed=7)
        second = split_train_val(examples, val_ratio=0.3, seed=7)
        self.assertEqual(first, second)

        # Une autre graine doit changer le découpage (sinon la graine est ignorée).
        other = split_train_val(examples, val_ratio=0.3, seed=8)
        self.assertNotEqual({e.post_id for e in first[1]}, {e.post_id for e in other[1]})

        # L'ordre d'entrée ne change pas le partage des articles.
        reversed_split = split_train_val(list(reversed(examples)), val_ratio=0.3, seed=7)
        self.assertEqual({e.post_id for e in first[1]}, {e.post_id for e in reversed_split[1]})

    def test_val_ratio_proportion(self):
        examples = self._train_examples()  # 10 articles × 2 commentaires
        train, val = split_train_val(examples, val_ratio=0.3, seed=2026)
        val_articles = {e.post_id for e in val}
        train_articles = {e.post_id for e in train}

        self.assertEqual(len(val_articles), 3)  # round(10 × 0.3)
        self.assertEqual(len(train_articles), 7)
        self.assertEqual(len(val), 6)           # 3 articles × 2 commentaires
        self.assertEqual(len(train), 14)
        self.assertFalse(val_articles & train_articles)

    def test_split_extremes(self):
        examples = self._train_examples()
        train, val = split_train_val(examples, val_ratio=0.0)
        self.assertEqual(train, examples)
        self.assertEqual(val, [])
        with self.assertRaises(ValueError):
            split_train_val(examples, val_ratio=1.0)
        with self.assertRaises(ValueError):
            split_train_val(examples, val_ratio=-0.1)

    def test_no_test_example_in_train_or_val(self):
        dataset = default_dataset()
        annotation_dir = write_dataset(self.root, dataset)
        examples = load_examples(annotation_dir)

        # Ensemble attendu lu directement dans le plan : la vérification ne dépend
        # pas de load_examples pour connaître la frontière test / train.
        plan = json.loads((annotation_dir / "plan.json").read_text(encoding="utf-8"))
        plan_test_articles = {a["post_id"] for a in plan["articles"] if a["split"] == "test"}
        plan_train_articles = {a["post_id"] for a in plan["articles"] if a["split"] == "train"}
        test_articles = {e.post_id for e in examples["test"]}
        test_ids = ids(examples["test"])
        self.assertEqual(test_articles, plan_test_articles)
        self.assertTrue(test_ids)

        train, val = split_train_val(examples["train"], val_ratio=0.3, seed=1)
        self.assertFalse(test_ids & ids(train))
        self.assertFalse(test_ids & ids(val))
        self.assertFalse(test_articles & {e.post_id for e in train})
        self.assertFalse(test_articles & {e.post_id for e in val})
        # train + val ne couvre que les articles du plan marqués « train ».
        self.assertEqual({e.post_id for e in train + val}, plan_train_articles)

    def test_subsample_keeps_whole_articles(self):
        examples = self._train_examples(many_articles(train_count=7))
        subsample = subsample_articles(examples, fraction=0.5, seed=5)

        kept_articles = {example.post_id for example in subsample}
        self.assertEqual(len(kept_articles), 4)  # round(7 × 0.5) = 4 (arrondi au pair)
        self.assertTrue(kept_articles <= {example.post_id for example in examples})
        self.assertEqual(
            len(subsample),
            sum(1 for example in examples if example.post_id in kept_articles),
        )
        self.assertEqual(subsample, subsample_articles(examples, fraction=0.5, seed=5))
        self.assertEqual(subsample_articles(examples, fraction=1.0), examples)
        with self.assertRaises(ValueError):
            subsample_articles(examples, fraction=0.0)
        with self.assertRaises(ValueError):
            subsample_articles(examples, fraction=1.5)


class ClassWeightsTest(unittest.TestCase):
    def test_hand_computed_case(self):
        # Effectifs : favorable 1, defavorable 2, neutre 1, hors_sujet 0.
        examples = [
            make_example(FAVORABLE, "c1"),
            make_example(DEFAVORABLE, "c2"),
            make_example(DEFAVORABLE, "c3"),
            make_example(NEUTRE, "c4"),
        ]
        weights = class_weights(examples)

        self.assertEqual(len(weights), len(LABELS))
        # w_c = N / (K × n_c) avec N = 4 et K = 3 classes présentes.
        self.assertAlmostEqual(weights[FAVORABLE], 4 / 3)
        self.assertAlmostEqual(weights[DEFAVORABLE], 4 / 6)
        self.assertAlmostEqual(weights[NEUTRE], 4 / 3)
        self.assertEqual(weights[HORS_SUJET], 0.0)  # classe absente
        mean = sum(weights[example.label] for example in examples) / len(examples)
        self.assertAlmostEqual(mean, 1.0)

    def test_empty_set(self):
        self.assertEqual(class_weights([]), [0.0, 0.0, 0.0, 0.0])

    def test_single_class(self):
        weights = class_weights([make_example(FAVORABLE, "c1")])
        self.assertEqual(weights[FAVORABLE], 1.0)
        self.assertEqual(sum(weights), 1.0)


class DescribeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_counts_by_split_label_and_section(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        stats = describe(load_examples(annotation_dir))

        self.assertEqual(stats["counts"], {"train": 7, "test": 3})
        self.assertEqual(stats["articles"], {"train": 4, "test": 3})
        self.assertEqual(
            stats["by_label"]["train"],
            {"favorable": 3, "defavorable": 1, "neutre": 2, "hors_sujet": 1},
        )
        self.assertEqual(
            stats["by_label"]["test"],
            {"favorable": 1, "defavorable": 1, "neutre": 1, "hors_sujet": 0},
        )
        self.assertEqual(stats["by_section"]["train"], {"4": 4, "5": 2, "6": 1})
        self.assertEqual(stats["by_section"]["test"], {"5": 1, "6": 1, "7": 1})
        # R2 : le compteur de lignes illisibles existe toujours (ici aucune).
        self.assertEqual(stats["excluded"]["unreadable_lines"], 0)

    def test_no_text_in_output(self):
        dataset = default_dataset()
        # Deux annotateurs, en accord (aucun effet sur les comptes) : leurs
        # identifiants ne doivent jamais apparaître dans une sortie.
        dataset.annotations.append(annotation("lefaso:1:c1", "A2", "favorable"))
        annotation_dir = write_dataset(self.root, dataset)
        examples = load_examples(annotation_dir)

        # Tout ce qui est du texte dans les fixtures (titres, commentaires, rubriques)
        # et tout le contenu textuel des Example, plus les identifiants de commentaire.
        # (Les ids de rubrique « 4 », « 5 »… apparaissent dans by_section : ce sont
        # des comptes par rubrique, pas du texte ; on vérifie leurs libellés à la place.)
        forbidden = {p["title"] for p in dataset.posts}
        forbidden |= {c["text"] for c in dataset.comments}
        for p in dataset.posts:
            forbidden |= set(p.get("section_path", []))
        everything = examples["train"] + examples["test"]
        forbidden |= {e.context for e in everything}
        forbidden |= {e.target for e in everything}
        forbidden |= {e.comment_id for e in everything}
        forbidden = {text for text in forbidden if text}
        self.assertGreaterEqual(len(forbidden), 20, "fixtures trop pauvres pour ce test")

        # Identifiants d'annotateur : jamais exposés (ni par describe, ni par la CLI).
        annotators = {item["annotator"] for item in dataset.annotations}
        annotators |= {item["annotator"] for item in dataset.articles}
        self.assertEqual(annotators, {"A1", "A2"})

        outputs = {"describe": json.dumps(describe(examples), ensure_ascii=False)}
        for name, argv in (
            ("cli_texte", ["describe", "--annotation-dir", str(annotation_dir)]),
            ("cli_json", ["describe", "--annotation-dir", str(annotation_dir), "--json"]),
        ):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.assertEqual(cli_main(argv), 0)
            outputs[name] = buffer.getvalue()

        for name, rendered in outputs.items():
            for text in forbidden:
                self.assertNotIn(text, rendered, f"{name} expose un texte interdit")
            for annotator in annotators:
                self.assertNotIn(
                    annotator, rendered, f"{name} expose un identifiant d'annotateur"
                )

    def test_plain_dict_has_no_excluded_key(self):
        stats = describe({"train": [make_example(FAVORABLE)], "test": []})
        self.assertEqual(stats["counts"], {"train": 1, "test": 0})
        self.assertNotIn("excluded", stats)

    def test_unknown_section_counted_as_question_mark(self):
        stats = describe({"train": [make_example(FAVORABLE)], "test": []})
        self.assertEqual(stats["by_section"]["train"], {"?": 1})


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_describe_json(self):
        annotation_dir = write_dataset(self.root, default_dataset())
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli_main(["describe", "--annotation-dir", str(annotation_dir), "--json"])
        self.assertEqual(code, 0)
        stats = json.loads(buffer.getvalue())
        self.assertEqual(stats["counts"], {"train": 7, "test": 3})

    def test_describe_errors_on_missing_plan(self):
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer):
            code = cli_main(["describe", "--annotation-dir", str(self.root / "absent")])
        self.assertEqual(code, 2)
        self.assertIn("ERREUR", buffer.getvalue())

    def test_train_commands_require_train_extra(self):
        """T2 est implémenté (§5) ; sans torch la commande échoue proprement (code 3).

        En même temps que l'implémentation T2 (cli.py ``train``/``curve``
        réelles), le test T1 « non implémenté » devient ce contrat
        d'environnement : sans l'extra ``[train]`` — simulé ici par des
        imports bloqués — aucune commande d'entraînement ne doit tenter
        une exécution ni lire des données : message explicite, code 3,
        jamais un crash d'import. En sous-processus : le blocage
        d'import est le seul moyen de tester la CLI sans torch quand
        l'extra est installé sur la machine.
        """
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['transformers'] = None\n"
            "sys.modules['numpy'] = None\n"
            "sys.argv = ['fasopulse_training', 'train', '--epochs', '1',\n"
            "            '--annotation-dir', 'nexistepas', '--out-dir', 'nexistepas']\n"
            "from fasopulse_training.cli import main\n"
            "try:\n"
            "    code = main()\n"
            "except SystemExit as exc:\n"
            "    code = int(exc.code or 0)\n"
            "print('CODE', code)\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CODE 3", result.stdout)
        # Message explicite, sans texte de commentaire ni chemin de données.
        self.assertIn("services/training[train]", result.stderr)

    def test_curve_requires_train_extra(self):
        """Même contrat pour ``curve`` : code 3, message explicite, sans torch."""
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['transformers'] = None\n"
            "sys.modules['numpy'] = None\n"
            "sys.argv = ['fasopulse_training', 'curve',\n"
            "            '--annotation-dir', 'nexistepas', '--out-dir', 'nexistepas']\n"
            "from fasopulse_training.cli import main\n"
            "try:\n"
            "    code = main()\n"
            "except SystemExit as exc:\n"
            "    code = int(exc.code or 0)\n"
            "print('CODE', code)\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CODE 3", result.stdout)
        self.assertIn("services/training[train]", result.stderr)


if __name__ == "__main__":
    unittest.main()


class WindowsPlanSourcesTests(unittest.TestCase):
    """Ajout de Claude (relecture T1) : plan.json écrit sous Windows, lu sous Linux (Colab/Kaggle)."""

    def test_backslash_sources_resolve(self):
        from fasopulse_training.data import _corpus_dir

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "data" / "anonymized" / "c1").mkdir(parents=True)
            cwd = os.getcwd()
            os.chdir(root)
            self.addCleanup(os.chdir, cwd)
            ann = Path("data") / "annotation"
            self.assertEqual(_corpus_dir(ann, "data\\anonymized\\c1").as_posix(), "data/anonymized/c1")
            os.chdir(root / "data")  # autre dossier courant : le repli par le nom doit marcher aussi
            self.assertEqual(_corpus_dir(Path("annotation"), "data\\anonymized\\c1").as_posix(), "anonymized/c1")
            os.chdir(cwd)  # Windows refuse de supprimer un dossier qui est le dossier courant

