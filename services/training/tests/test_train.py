"""Tests de T2 — partie rapide (pur Python, sans torch, sans transformers).

Vérifie le cahier des charges §5/§6 pour tout ce qui ne nécessite pas
d'entraînement réel :

- ``TrainConfig`` : champs exacts du §5 ;
- ``run_id`` : format ``AAAAMMJJ-HHMM-<version>-<nom court>-f<fraction>`` ;
- ``run.json`` : contrat écrit par ``build_run_json``/``write_run_json``,
  validé par ``inference-api.read_run_json`` (preuve d'interopérabilité,
  **sans** dépendance d'exécution du training vers inference) ;
- métriques macro-F1/exactitude codées en pur Python (cas calculés à la main) ;
- **critère §6 clé** : l'entraînement ne lit jamais ``data["test"]``
  (espion sur le point d'accès unique
  :func:`fasopulse_training.train._load_examples`) ;
- orchestration de ``curve`` : un ``train`` par fraction, fractions
  dédoublées, ``curve.json`` d'agrégats sans aucun texte ;
- CLI ``train``/``curve`` : options hors bornes → code 2 ; échec
  d'environnement simulé → code 3 avec le message d'installation.

Les entraînements réels (courts, modèle minuscule local) sont dans
``test_train_slow.py`` et ne tournent qu'avec ``FASOPULSE_SLOW=1``.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock as mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from fasopulse_common import POSITIONS

from fasopulse_training import train as mod_train
from fasopulse_training.cli import main as cli_main
from fasopulse_training.data import LABELS, Example
from fasopulse_training.train import (
    DEFAULT_SEP,
    DEVICES,
    TrainConfig,
    accuracy,
    build_run_id,
    build_run_json,
    est_meilleure,
    format_fraction,
    macro_f1,
    model_short_name,
    prepare_examples,
    resolve_device,
    sha256_file,
    write_run_json,
)

from .fake_torch import FauxNumpy, FauxTorch, FauxTransformers
from .fixtures import many_articles, write_dataset

# Interopérabilité de contrat : le vrai lecteur de ``services/inference-api``
# (pur Python, sans torch) valide ce que le training écrit. Le chemin de
# l'autre service est étendu localement : c'est un test, pas une
# dépendance d'exécution du module ``fasopulse_training.train``.
_INF_SRC = Path(__file__).resolve().parents[2] / "inference-api" / "src"
try:
    if str(_INF_SRC) not in sys.path:
        sys.path.insert(0, str(_INF_SRC))
    from fasopulse_inference.predictor import read_run_json
except ImportError:  # pragma: no cover — service absent (peu probable ici)
    read_run_json = None

HORIZON = dt.datetime(2026, 11, 2, 15, 30, tzinfo=dt.timezone.utc)


def exemple(label: int, comment_id: str, post_id: str) -> Example:
    return Example(
        comment_id=comment_id,
        post_id=post_id,
        section=None,
        context="Titre fictif",
        target="Texte fictif.",
        label=label,
        ironie=False,
        toxique=False,
    )


def textes_interdits() -> set[str]:
    """Tout texte des fixtures (titres, commentaires) : jamais dans une sortie."""
    interdits = {f"Article fictif {i}" for i in range(1, 101)}
    for i in range(1, 101):
        for j in range(1, 4):
            interdits.add(f"Commentaire fictif {i}-{j}.")
    interdits.add("Titre fictif")
    interdits.add("Texte fictif.")
    return interdits


class TrainConfigTest(unittest.TestCase):
    """§5 : champs exacts, dans l'ordre, avec les valeurs par défaut."""

    def test_champs_et_defauts(self):
        # Les 11 champs du §5, puis deux ajouts **additifs** documentés
        # (R1/R2 de la reprise 2026-11-04) : device et fp16.
        self.assertEqual(
            [f.name for f in dataclasses.fields(TrainConfig)],
            ["base_model", "version", "max_length", "epochs", "lr", "batch_size",
             "weight_decay", "warmup_ratio", "seed", "fraction", "val_ratio",
             "device", "fp16"],
        )
        cfg = TrainConfig()
        self.assertEqual(cfg.base_model, "xlm-roberta-base")
        self.assertEqual(cfg.version, "v1")
        self.assertEqual(cfg.max_length, 256)
        self.assertEqual(cfg.epochs, 4)
        self.assertEqual(cfg.lr, 2e-5)
        self.assertEqual(cfg.batch_size, 16)
        self.assertEqual(cfg.weight_decay, 0.01)
        self.assertEqual(cfg.warmup_ratio, 0.1)
        self.assertEqual(cfg.seed, 2026)
        self.assertEqual(cfg.fraction, 1.0)
        self.assertEqual(cfg.val_ratio, 0.1)
        # Ajouts additifs R1/R2 : auto = cuda si disponible, fp16 désactivé.
        self.assertEqual(cfg.device, "auto")
        self.assertIs(cfg.fp16, False)

    def test_config_serialisable(self):
        # ``config`` du run.json = TrainConfig sérialisé, prêt pour json.dumps.
        cfg = TrainConfig(base_model="modeles/mon-modele", version="v2", epochs=2)
        self.assertEqual(json.loads(json.dumps(dataclasses.asdict(cfg))), {
            "base_model": "modeles/mon-modele", "version": "v2", "max_length": 256,
            "epochs": 2, "lr": 2e-5, "batch_size": 16, "weight_decay": 0.01,
            "warmup_ratio": 0.1, "seed": 2026, "fraction": 1.0, "val_ratio": 0.1,
            "device": "auto", "fp16": False,
        })


class ResolveDeviceTest(unittest.TestCase):
    """R1 : résolution du périphérique — fonction **pure**, sans torch.

    ``resolve_device(demande, cuda_disponible)`` ne lit ni torch ni
    l'environnement : les quatre combinaisons sont testées ici sur une
    machine sans GPU, sans importer l'extra ``[train]``.
    """

    def test_auto_suit_la_disponibilite_cuda(self):
        self.assertEqual(resolve_device("auto", True), "cuda")
        self.assertEqual(resolve_device("auto", False), "cpu")

    def test_cpu_est_toujours_respecte(self):
        # cpu demandé : même avec un GPU disponible, on reste sur cpu.
        self.assertEqual(resolve_device("cpu", True), "cpu")
        self.assertEqual(resolve_device("cpu", False), "cpu")

    def test_cuda_disponible_est_respecte(self):
        self.assertEqual(resolve_device("cuda", True), "cuda")

    def test_cuda_absent_echoue_clairement(self):
        with self.assertRaises(ValueError) as attrape:
            resolve_device("cuda", False)
        message = str(attrape.exception)
        self.assertIn("cuda", message)
        self.assertIn("--device", message)
        # Message d'erreur sans donnée : il ne cite que les options.
        self.assertNotIn("Commentaire", message)

    def test_valeur_inconnue_refusee(self):
        for demande in ("gpu", "CUDA", "", "tpu"):
            with self.assertRaises(ValueError):
                resolve_device(demande, True)
        self.assertEqual(DEVICES, ("auto", "cpu", "cuda"))


class RunIdTest(unittest.TestCase):
    """Format ``AAAAMMJJ-HHMM-<version>-<nom court>-f<fraction>``."""

    def test_format_nom_publication(self):
        self.assertEqual(
            build_run_id("xlm-roberta-base", "v1", 1.0, now=HORIZON),
            "20261102-1530-v1-xlm-roberta-base-f1",
        )
        self.assertEqual(
            build_run_id("Davlan/afro-xlmr-base", "v2", 0.5, now=HORIZON),
            "20261102-1530-v2-afro-xlmr-base-f0.5",
        )

    def test_nom_court_de_chemin_local(self):
        # Dernier segment du chemin (formes POSIX et Windows), jamais le chemin
        # entier : le run_id doit rester court et sûr à tout endroit.
        self.assertEqual(model_short_name("/modeles/twitter-xlm-roberta-base"),
                         "twitter-xlm-roberta-base")
        self.assertEqual(model_short_name("modeles\\twitter-xlm-roberta-base\\"),
                         "twitter-xlm-roberta-base")
        self.assertEqual(model_short_name("xlm-roberta-base"), "xlm-roberta-base")

    def test_fraction_compacte(self):
        for fraction, attendu in ((1.0, "f1"), (0.75, "f0.75"), (0.5, "f0.5"), (0.25, "f0.25")):
            self.assertEqual("f" + format_fraction(fraction), attendu)
            run_id = build_run_id("m", "v1", fraction, now=HORIZON)
            self.assertTrue(run_id.endswith(attendu), run_id)


class MacroF1Test(unittest.TestCase):
    """Métriques pur Python : cas calculés à la main, définitions figées."""

    def test_predictions_parfaites(self):
        self.assertEqual(macro_f1([0, 1, 2, 3], [0, 1, 2, 3]), 1.0)
        self.assertEqual(accuracy([0, 1, 2, 3], [0, 1, 2, 3]), 1.0)

    def test_cas_mixte_calcule(self):
        # Pour chaque label : 1 vrai positif, 1 faux positif, 1 faux négatif
        # → F1 = 0.5 par label, macro = 0.5, exactitude = 0.5.
        self.assertEqual(macro_f1([0, 0, 1, 1], [0, 1, 0, 1]), 0.5)
        self.assertEqual(accuracy([0, 0, 1, 1], [0, 1, 0, 1]), 0.5)

    def test_tout_predire_le_meme_label_vaut_le_calcul_exact(self):
        # Définition « scikit-learn sans labels= » : labels = union de
        # y_true et y_pred. Pour le label prédit : 1 tp / 3 fp — F1 = 2/5 =
        # 0.4 ; les trois autres labels : F1 = 0.0 (aucun tp) → macro =
        # 0.1. Exactitude = 0.25.
        self.assertEqual(macro_f1([0, 1, 2, 3], [0, 0, 0, 0]), 0.1)
        self.assertEqual(accuracy([0, 1, 2, 3], [0, 0, 0, 0]), 0.25)
        # Tout faux : F1 = 0 pour chaque label, jamais une valeur négative.
        self.assertEqual(macro_f1([0, 0, 1, 1], [1, 1, 0, 0]), 0.0)

    def test_listes_vides_sans_erreur(self):
        # Droit 9 : non calculable, jamais un crash ni une valeur inventée.
        self.assertEqual(macro_f1([], []), 0.0)
        self.assertEqual(accuracy([], []), 0.0)


class EstMeilleureTest(unittest.TestCase):
    """Règle de sélection du meilleur epoch, figée par cas à la main.

    La fonction :func:`fasopulse_training.train.est_meilleure` est
    exactement ce que la boucle d'epochs exécute : premier tour retenu,
    ensuite « strictement supérieur » seulement (à égalité, le premier
    epoch atteint reste le champion).
    """

    def test_progression_le_second_est_retenu(self):
        # macro-F1 0.2 puis 0.7 : le premier est gardé (premier tour), le
        # second le remplace (0.7 > 0.2), le troisième (0.3) est rejeté.
        self.assertTrue(est_meilleure(0.2, None))
        self.assertTrue(est_meilleure(0.7, 0.2))
        self.assertFalse(est_meilleure(0.3, 0.7))

    def test_regression_le_premier_est_garde(self):
        # macro-F1 0.9 puis 0.1 : le champion 0.9 n'est pas battu.
        self.assertTrue(est_meilleure(0.9, None))
        self.assertFalse(est_meilleure(0.1, 0.9))

    def test_egalite_stricte_le_premier_garde(self):
        # 0.5 puis 0.5 : pas de dépassement strict → premier gardé.
        self.assertTrue(est_meilleure(0.5, None))
        self.assertFalse(est_meilleure(0.5, 0.5))

    def test_premier_tour_champion_none_toujours_retenu(self):
        # Sans champion, tout candidat est retenu (c'est le premier epoch).
        self.assertTrue(est_meilleure(0.0, None))
        self.assertTrue(est_meilleure(1.0, None))

    def test_nan_jamais_retenu_par_comparaison(self):
        # Comportement figé (docstring) : nan > x vaut False, donc un
        # macro NaN n'est jamais retenu après un champion, et un
        # champion NaN ne peut plus être battu ; seul le « premier
        # tour » retient un NaN (règle appliquée telle quelle).
        nan = float("nan")
        self.assertFalse(est_meilleure(nan, 0.5))
        self.assertFalse(est_meilleure(1.0, nan))
        self.assertTrue(est_meilleure(nan, None))


class RunJsonContractTest(unittest.TestCase):
    """Contrat run.json : écrit pur Python, lu par inference-api.read_run_json."""

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root = Path(cache.name)
        # Fixture réelle du service (100 % inventée) : fournit les fichiers
        # dont l'empreinte SHA-256 figure dans ``run.json``.
        self.annotation_dir = write_dataset(self.root, many_articles(4, per_article=2))
        cfg = TrainConfig(base_model="xlm-roberta-base", version="v1", max_length=64)
        prepared = mod_train.Prepared(
            train=[exemple(0, "c1", "p1"), exemple(1, "c2", "p1")],
            val=[exemple(2, "c3", "p2")],
        )
        meta = build_run_json(
            cfg,
            run_id=build_run_id(cfg.base_model, cfg.version, cfg.fraction, now=HORIZON),
            prepared=prepared,
            val_metrics={"macro_f1": 0.5, "accuracy": 0.25},
            plan_sha256=sha256_file(self.annotation_dir / "plan.json"),
            annotations_sha256=sha256_file(self.annotation_dir / "annotations.jsonl"),
            sep=DEFAULT_SEP,
            created_at=HORIZON.isoformat(),
        )
        self.meta = meta
        self.run_dir = self.root / "models" / meta["run_id"]
        self.chemin_run_json = write_run_json(self.run_dir, meta)

    def test_le_lecteur_inference_valide_le_contrat(self):
        if read_run_json is None:
            self.skipTest("inference-api absent : contrat non vérifiable ici")
        lu = read_run_json(self.run_dir)
        self.assertEqual(lu["run_id"], self.meta["run_id"])
        self.assertEqual(lu["version"], "v1")
        self.assertEqual(tuple(lu["labels"]), LABELS)
        self.assertEqual(lu["context_separator"], DEFAULT_SEP)
        self.assertEqual(lu["max_length"], 64)

    def test_labels_fixes_par_le_schema_gele(self):
        # R3 : l'ordre des labels est celui du schéma gelé ``fasopulse_common``,
        # répercuté dans le fichier écrit (pas seulement en mémoire).
        self.assertEqual(tuple(self.meta["labels"]), LABELS)
        self.assertEqual(tuple(self.meta["labels"]), tuple(p.value for p in POSITIONS))
        ecrit = json.loads(self.chemin_run_json.read_text(encoding="utf-8"))
        self.assertEqual(list(ecrit["labels"]), list(LABELS))

    def test_contenu_complet(self):
        ecrit = json.loads(self.chemin_run_json.read_text(encoding="utf-8"))
        self.assertEqual(ecrit["base_model"], "xlm-roberta-base")
        self.assertEqual(ecrit["config"], dataclasses.asdict(TrainConfig(
            base_model="xlm-roberta-base", version="v1", max_length=64)))
        self.assertEqual(ecrit["data"]["train"], 2)
        self.assertEqual(ecrit["data"]["val"], 1)
        self.assertEqual(ecrit["data"]["by_label"], {
            "favorable": 1, "defavorable": 1, "neutre": 0, "hors_sujet": 0})
        self.assertEqual(ecrit["data"]["val_by_label"], {
            "favorable": 0, "defavorable": 0, "neutre": 1, "hors_sujet": 0})
        self.assertEqual(ecrit["val_metrics"], {"macro_f1": 0.5, "accuracy": 0.25})
        # R1 : le périphérique effectif figure dans config.device (c'est
        # train() qui remplace « auto » par cpu/cuda avant l'appel).
        self.assertEqual(ecrit["config"]["device"], "auto")
        self.assertIs(ecrit["config"]["fp16"], False)
        self.assertEqual(ecrit["created_at"], HORIZON.isoformat())
        for cle, nom_fichier in (("plan_sha256", "plan.json"),
                                 ("annotations_sha256", "annotations.jsonl")):
            self.assertEqual(ecrit["data"][cle],
                             sha256_file(self.annotation_dir / nom_fichier))

    def test_sans_validation_val_metrics_vide(self):
        # Droit 9/R9 : validation vide → métrique non calculable, jamais inventée.
        vide = build_run_json(
            TrainConfig(), "id", mod_train.Prepared(train=[], val=[]), None, "a", "b"
        )
        self.assertEqual(vide["val_metrics"], {})

    def test_aucun_texte_de_commentaire(self):
        rendu = json.dumps(self.meta, ensure_ascii=False)
        for texte in textes_interdits():
            self.assertNotIn(texte, rendu, f"{texte} expose un texte interdit")


# --------------------------------------------------------------------------- #
# Critère §6 — « aucun accès au split test » : espion sur le point
# d'accès unique ``_load_examples`` (variantes rapides ci-dessous ; la
# variante sur l'entraînement réel est dans ``test_train_slow.py``).
# --------------------------------------------------------------------------- #
class EspionData(dict):
    """dict qui compte les accès au seul ``data["test"]`` et les refuse."""

    hits = 0

    def __getitem__(self, cle):
        if cle == "test":
            EspionData.hits += 1
            raise AssertionError("le split test a été lu (jamais cédé)")
        return dict.__getitem__(self, cle)

    def get(self, cle, defaut=None):
        if cle == "test":
            EspionData.hits += 1
            raise AssertionError("le split test a été lu via get (jamais cédé)")
        return dict.get(self, cle, defaut)


class PrepareExamplesTest(unittest.TestCase):
    """:func:`prepare_examples` ne lit que ``data["train"]``, jamais le test."""

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root = Path(cache.name)
        # 4 articles : 3 train (2 commentaires chacun), 1 test (empoisonné
        # par l'espion : s'il entrait quelque part, les comptes divergeraient).
        self.dataset = many_articles(4, per_article=2, train_count=3)
        self.annotation_dir = write_dataset(self.root, self.dataset)

    def test_seul_train_est_parcouru_et_le_test_est_refuse(self):
        charge_reel = mod_train._load_examples

        def espion(annotation_dir, **kwargs):
            lor = charge_reel(annotation_dir, **kwargs)
            espion.controverse = {"train": len(lor["train"]), "test": len(lor["test"])}
            return EspionData(lor)

        espion.controverse = {}
        with mock.patch.object(mod_train, "_load_examples", espion):
            EspionData.hits = 0
            prepared = prepare_examples(TrainConfig(), self.annotation_dir)

        # Le fixture : 3 articles train (6 ex) ; 1 article test (2 ex).
        self.assertEqual(espion.controverse, {"train": 6, "test": 2})
        # Aucun accès au split test : l'espion refuse ``data["test"]`` et
        # ``prepare_examples`` n'a jamais tenté de le lire.
        self.assertFalse(EspionData.hits)
        # Les listes ne contiennent RIEN du test ni du plan « test » :
        articles_entrainement = {e.post_id for e in prepared.train}
        articles_val = {e.post_id for e in prepared.val}
        self.assertTrue(articles_entrainement <= {"lefaso:1", "lefaso:2", "lefaso:3"})
        self.assertTrue(articles_val <= {"lefaso:1", "lefaso:2", "lefaso:3"})
        self.assertFalse(articles_entrainement & articles_val)
        self.assertTrue(articles_entrainement)  # au moins un article resté
        for article_test in {"lefaso:4"}:
            self.assertNotIn(article_test, articles_entrainement | articles_val)
        ids_exemples = {e.comment_id for e in prepared.train + prepared.val}
        self.assertNotIn("lefaso:4:c1", ids_exemples)
        self.assertNotIn("lefaso:4:c2", ids_exemples)
        self.assertFalse(EspionData.hits)

    def test_fraction_emboitee_a_graine_egale(self):
        # Même graine : le sous-ensemble de f(0.5) est inclus dans f(1.0)
        # (propriété voulue pour la courbe d'apprentissage), et la validation
        # reste identique d'un point à l'autre.
        cfg = TrainConfig(seed=2026, val_ratio=0.1)
        moitie = prepare_examples(dataclasses.replace(cfg, fraction=0.5), self.annotation_dir)
        tout = prepare_examples(cfg, self.annotation_dir)
        self.assertTrue({e.comment_id for e in moitie.train}
                        <= {e.comment_id for e in tout.train})
        self.assertEqual([e.comment_id for e in moitie.val],
                         [e.comment_id for e in tout.val])

    def test_determinisme_a_graine_egale(self):
        premier = prepare_examples(TrainConfig(seed=3), self.annotation_dir)
        encore = prepare_examples(TrainConfig(seed=3), self.annotation_dir)
        self.assertEqual([e.comment_id for e in premier.train],
                         [e.comment_id for e in encore.train])

    def test_ensemble_vide_explique(self):
        # Fixture sans annotation (annotations.jsonl vide) : l'erreur est
        # explicite, pas un crash ni un run vide.
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        racine = Path(cache.name)
        dataset = many_articles(2, per_article=2)
        dataset.annotations = []
        annotation_dir = write_dataset(racine, dataset)
        with self.assertRaises(ValueError) as attrape:
            prepare_examples(TrainConfig(), annotation_dir)
        self.assertIn("aucun exemple", str(attrape.exception))


class _CudaFactice:
    """Disponibilité CUDA simulée (aucun import torch dans ces tests)."""

    def __init__(self, disponible: bool):
        self.disponible = disponible

    def is_available(self) -> bool:
        return self.disponible


class FauxTorchMinimal:
    """Le strict nécessaire de ``train()`` avant la lecture des données."""

    def __init__(self, cuda_disponible: bool):
        self.cuda = _CudaFactice(cuda_disponible)


class PeripheriqueTrainTest(unittest.TestCase):
    """R1/R2 : le périphérique est résolu **avant** toute lecture de données.

    ``_imports_lourds`` est remplacé par un faux torch : ces tests restent
    rapides et passent sans torch installé. Le dossier d'annotation
    n'existe pas — si le code lisait les données avant de résoudre le
    périphérique, l'erreur serait un ``OSError``, pas le ``ValueError``
    attendu.
    """

    def test_cuda_demande_absent_echoue_avant_les_donnees(self):
        faux = FauxTorchMinimal(cuda_disponible=False)
        with mock.patch.object(mod_train, "_imports_lourds", lambda: (faux, None, None)):
            with self.assertRaises(ValueError) as attrape:
                mod_train.train(
                    TrainConfig(device="cuda"),
                    Path("/annotation-inexistante"),
                    Path("/sortie-inexistante"),
                )
        self.assertIn("cuda", str(attrape.exception))
        self.assertIn("--device", str(attrape.exception))

    def test_fp16_sur_cpu_refuse_avant_les_donnees(self):
        faux = FauxTorchMinimal(cuda_disponible=False)
        with mock.patch.object(mod_train, "_imports_lourds", lambda: (faux, None, None)):
            with self.assertRaises(ValueError) as attrape:
                mod_train.train(
                    TrainConfig(device="cpu", fp16=True),
                    Path("/annotation-inexistante"),
                    Path("/sortie-inexistante"),
                )
        self.assertIn("fp16", str(attrape.exception))


class FauxTrainTest(unittest.TestCase):
    """R1/R2 : les déplacements et le chemin fp16 sont **observés**.

    ``train()`` est exécuté en entier avec un faux torch/transformers
    instrumenté (``tests/fake_torch.py``) : données, découpage, métriques
    et ``run.json`` restent les vrais code/fichiers, mais modèle,
    tenseurs, autocast et GradScaler sont des espions. Aucun vrai CUDA,
    aucun import torch réel : ces tests restent rapides et verts sous
    ``python -S``.

    Chaque test échoue si le déplacement correspondant disparaît de
    ``train()`` : ``model.to(device)``, ``_sur_peripherique`` (lots),
    paramètre ``device`` de ``_evaluer``, ``replace(cfg, device=...)``,
    ou l'usage d'``autocast``/``GradScaler``.
    """

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root = Path(cache.name)
        self.annotation_dir = write_dataset(
            self.root, many_articles(4, per_article=2, train_count=3)
        )
        self.out_dir = self.root / "models"
        self.evaluations: list[str] = []

    def executer(self, *, cuda_disponible: bool, device: str = "auto",
                 fp16: bool = False):
        """Lance ``train()`` avec le faux torch ; renvoie (faux torch, run.json)."""
        faux_torch = FauxTorch(cuda_disponible)
        faux_transformers = FauxTransformers(faux_torch)
        cfg = TrainConfig(
            base_model="faux/modele",
            version="v1",
            max_length=32,
            epochs=1,
            lr=1e-4,
            batch_size=2,
            val_ratio=1 / 3,
            seed=2026,
            fraction=1.0,
            device=device,
            fp16=fp16,
        )
        vrai_evaluer = mod_train._evaluer

        def espion_evaluer(torch, model, tokenizer, exemples, cfg, device="cpu"):
            self.evaluations.append(device)
            return vrai_evaluer(
                torch, model, tokenizer, exemples, cfg, device=device
            )

        with mock.patch.object(
            mod_train, "_imports_lourds",
            lambda: (faux_torch, FauxNumpy(), faux_transformers),
        ):
            with mock.patch.object(mod_train, "_evaluer", espion_evaluer):
                with redirect_stdout(io.StringIO()):
                    run_dir = mod_train.train(cfg, self.annotation_dir, self.out_dir)
        meta = json.loads(
            (Path(run_dir) / "run.json").read_text(encoding="utf-8")
        )
        return faux_torch, meta

    def test_deplacements_modele_lots_evaluation_sur_cuda(self):
        # P1 : modèle, lots (tokenizer) et évaluateur vont bien sur cuda.
        faux, _ = self.executer(cuda_disponible=True, device="auto")
        modele = faux.modeles[0]
        # 1) model.to(device) : sans cet appel, la liste reste vide.
        self.assertEqual(modele.deplacements, ["cuda"])
        # 2) _sur_peripherique : 2 lots d'entraînement + 1 lot de validation,
        #    deux tenseurs par lot (input_ids, attention_mask).
        self.assertEqual(len(faux.deplacements_lots), 6)
        self.assertEqual(set(faux.deplacements_lots), {"cuda"})
        # 3) device transmis à _evaluer : sans le paramètre, l'espion
        #    enregistrerait le défaut « cpu ».
        self.assertEqual(self.evaluations, ["cuda"])
        # 4) poids de perte et labels créés directement sur cuda.
        self.assertEqual(faux.poids_perte[0].device, "cuda")
        labels = [t for t in faux.creations_tenseurs if t.dtype == faux.long]
        self.assertTrue(labels)
        self.assertEqual({tenseur.device for tenseur in labels}, {"cuda"})

    def test_run_json_device_effectif_auto_resolu_cpu(self):
        # P2 : la demande « auto » n'est jamais écrite telle quelle ; le
        # run.json reçoit le périphérique effectif (cpu ici).
        faux, meta = self.executer(cuda_disponible=False, device="auto")
        self.assertEqual(meta["config"]["device"], "cpu")
        self.assertNotEqual(meta["config"]["device"], "auto")
        self.assertEqual(faux.modeles[0].deplacements, ["cpu"])
        self.assertEqual(faux.cuda.graines, [])

    def test_cuda_disponible_choisit_cuda_et_lecrit(self):
        # P3 : c'est bien torch.cuda.is_available() qui pilote
        # resolve_device ; un « False » codé en dur échouerait ici.
        faux, meta = self.executer(cuda_disponible=True, device="auto")
        self.assertEqual(meta["config"]["device"], "cuda")
        self.assertEqual(faux.modeles[0].deplacements, ["cuda"])
        self.assertEqual(self.evaluations, ["cuda"])
        # La graine CUDA n'est appliquée que si cuda est réellement choisi.
        self.assertEqual(faux.cuda.graines, [2026])

    def test_fp16_active_autocast_et_gradscaler_sur_cuda(self):
        # P4 : autocast float16 + GradScaler effectivement utilisés.
        faux, meta = self.executer(cuda_disponible=True, device="cuda", fp16=True)
        actifs = [appel for appel in faux.autocasts if appel["enabled"]]
        self.assertTrue(actifs, "torch.autocast n'a pas été appelé (fp16)")
        self.assertEqual(actifs[0]["device_type"], "cuda")
        self.assertEqual(actifs[0]["dtype"], "float16")
        self.assertEqual(len(faux.scalers), 1)
        self.assertTrue(faux.scalers[0].enabled)
        # 2 lots d'entraînement : scale/step appelés pour chacun.
        self.assertEqual(len(faux.scalers[0].scales), 2)
        self.assertEqual(faux.scalers[0].steps, 2)
        self.assertEqual(faux.scalers[0].updates, 2)
        self.assertIs(meta["config"]["fp16"], True)


# --------------------------------------------------------------------------- #
# Courbe d'apprentissage — orchestration (train mocké, rapide, sans torch).
# --------------------------------------------------------------------------- #
class CurveOrchestrationTest(unittest.TestCase):
    """``curve`` appelle ``train`` une fois par fraction et écrit ``curve.json``."""

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.out_dir = Path(cache.name) / "courbe"
        self.out_dir.mkdir(parents=True)
        self.appels = []

    def fake_train(self, cfg_point, annotation_dir, out_dir, sep=DEFAULT_SEP, now=None):
        """Remplace :func:`mod_train.train` : écrit un run.json au contrat."""
        self.appels.append(cfg_point.fraction)
        run_id = build_run_id(cfg_point.base_model, cfg_point.version,
                              cfg_point.fraction, now=HORIZON)
        meta = {
            "run_id": run_id,
            "version": "v1",
            "data": {"train": int(100 * cfg_point.fraction), "val": 10},
            "val_metrics": {"macro_f1": 0.5, "accuracy": 0.6},
        }
        write_run_json(Path(out_dir) / run_id, meta)
        return Path(out_dir) / run_id

    def test_fractions_rangees_et_agregats_ecrits(self):
        cfg = TrainConfig(seed=7)
        with mock.patch.object(mod_train, "train", self.fake_train):
            with redirect_stdout(io.StringIO()):
                chemin = mod_train.curve(cfg, "/cache/annotation", self.out_dir,
                                         fractions=[1.0, 0.5, 0.25, 0.5], now=HORIZON)
        # Dédoublées et triées en croissant.
        self.assertEqual(self.appels, [0.25, 0.5, 1.0])
        courbe = json.loads(Path(chemin).read_text(encoding="utf-8"))
        self.assertEqual(courbe["version"], "v1")
        self.assertEqual(courbe["seed"], 7)
        self.assertEqual(courbe["base_model"], "xlm-roberta-base")
        self.assertEqual([p["fraction"] for p in courbe["points"]], [0.25, 0.5, 1.0])
        self.assertEqual([p["train"] for p in courbe["points"]], [25, 50, 100])
        self.assertEqual([p["val"] for p in courbe["points"]], [10, 10, 10])
        for point in courbe["points"]:
            self.assertEqual(point["val_metrics"], {"macro_f1": 0.5, "accuracy": 0.6})

    def test_curve_json_ne_loge_aucun_texte(self):
        cfg = TrainConfig()
        with mock.patch.object(mod_train, "train", self.fake_train):
            with redirect_stdout(io.StringIO()):
                chemin = mod_train.curve(cfg, "/cache", self.out_dir, fractions=[0.5], now=HORIZON)
        rendu = Path(chemin).read_text(encoding="utf-8")
        for texte in textes_interdits():
            self.assertNotIn(texte, rendu, f"{texte} expose un texte interdit")

    def test_fractions_invalides_refusees_avant_tout_train(self):
        with mock.patch.object(mod_train, "train", self.fake_train):
            for mauvaises in ([0.0], [1.2], []):
                with self.assertRaises(ValueError):
                    mod_train.curve(TrainConfig(), "/cache", self.out_dir,
                                    fractions=mauvaises)
        self.assertEqual(self.appels, [])  # un mauvais arrangement n'entraîne rien


# --------------------------------------------------------------------------- #
# CLI — train/curve : validations (code 2), code 3 sans extra, câblage de
# la config. Tout est mocké : jamais un entraînement réel depuis un test.
# --------------------------------------------------------------------------- #
class CliEntrainementTest(unittest.TestCase):
    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root = Path(cache.name)
        self.annotation_dir = write_dataset(self.root, many_articles(4, per_article=2))

    def test_options_hors_bornes_bloquent_avant_tout(self):
        cas = [
            (["--epochs", "0"], "--epochs"),
            (["--learning-rate", "-1"], "--learning-rate"),
            (["--batch-size", "-3"], "--batch-size"),
            (["--max-length", "0"], "--max-length"),
            (["--val-ratio", "1.0"], "--val-ratio"),
            (["--fraction", "0"], "--fraction"),
            # R2 : fp16 n'a de sens que sur CUDA, refusé tôt sur cpu.
            (["--fp16", "--device", "cpu"], "--fp16"),
        ]
        for options, garde in cas:
            coffre = io.StringIO()
            with redirect_stderr(coffre):
                code = cli_main(["train", *options,
                                 "--annotation-dir", str(self.annotation_dir)])
            self.assertEqual(code, 2, coffre.getvalue())
            self.assertIn(garde, coffre.getvalue())

    def test_curve_fraction_hors_bornes(self):
        coffre = io.StringIO()
        with redirect_stderr(coffre):
            code = cli_main(["curve", "--fractions", "0",
                             "--annotation-dir", str(self.annotation_dir)])
        self.assertEqual(code, 2)
        self.assertIn("--fractions", coffre.getvalue())

    def test_code_3_sans_extra_simule(self):
        # Le mock lève exactement ce que lève torch/transformers absents :
        # la CLI doit traduire en code 3 avec le message d'installation.
        def eclate(*args, **kwargs):
            raise ImportError("torch: import de simulé manquant")

        with mock.patch.object(mod_train, "train", eclate):
            coffre = io.StringIO()
            with redirect_stderr(coffre):
                code = cli_main(["train", "--annotation-dir", str(self.annotation_dir)])
        self.assertEqual(code, 3)
        self.assertIn("services/training[train]", coffre.getvalue())

    def test_curve_code_3_sans_extra_simule(self):
        def eclate(*args, **kwargs):
            raise ImportError("transformers: manquant simulé")

        with mock.patch.object(mod_train, "curve", eclate):
            coffre = io.StringIO()
            with redirect_stderr(coffre):
                code = cli_main(["curve", "--annotation-dir", str(self.annotation_dir)])
        self.assertEqual(code, 3)
        self.assertIn("services/training[train]", coffre.getvalue())

    def test_cablage_de_la_config(self):
        # Les options CLI atteignent ``train()`` sous forme de TrainConfig.
        capture = {}

        def faux_train(cfg, annotation_dir, out_dir, sep=DEFAULT_SEP, now=None):
            capture["cfg"] = cfg
            capture["sep"] = sep
            capture["annotation_dir"] = annotation_dir
            return Path(out_dir) / "faux"

        with mock.patch.object(mod_train, "train", faux_train):
            with redirect_stdout(io.StringIO()):
                code = cli_main([
                    "train",
                    "--base-model", "modeles/local",
                    "--version", "v2",
                    "--epochs", "2",
                    "--learning-rate", "5e-5",
                    "--batch-size", "8",
                    "--max-length", "128",
                    "--weight-decay", "0.02",
                    "--warmup-ratio", "0.15",
                    "--seed", "11",
                    "--fraction", "0.25",
                    "--val-ratio", "0.2",
                    "--sep", " ‖ ",
                    "--device", "cuda",
                    "--fp16",
                    "--annotation-dir", str(self.annotation_dir),
                ])
        self.assertEqual(code, 0)
        cfg = capture["cfg"]
        self.assertIsInstance(cfg, TrainConfig)
        self.assertEqual(cfg.base_model, "modeles/local")
        self.assertEqual(cfg.version, "v2")
        self.assertEqual(cfg.epochs, 2)
        self.assertEqual(cfg.lr, 5e-5)
        self.assertEqual(cfg.batch_size, 8)
        self.assertEqual(cfg.max_length, 128)
        # Options précédemment absentes du test de câblage (W4) :
        self.assertEqual(cfg.weight_decay, 0.02)
        self.assertEqual(cfg.warmup_ratio, 0.15)
        self.assertEqual(cfg.seed, 11)
        self.assertEqual(cfg.fraction, 0.25)
        self.assertEqual(cfg.val_ratio, 0.2)
        # R1/R2 : périphérique et précision mixte atteignent TrainConfig.
        self.assertEqual(cfg.device, "cuda")
        self.assertIs(cfg.fp16, True)
        self.assertEqual(capture["sep"], " ‖ ")
        self.assertEqual(capture["annotation_dir"], self.annotation_dir)

    def test_cablage_de_curve(self):
        fractions_recues = {}

        def faux_curve(cfg, annotation_dir, out_dir, fractions=(), sep=DEFAULT_SEP, now=None):
            fractions_recues.update(fractions=list(fractions), annotation_dir=annotation_dir)
            return Path(out_dir) / mod_train.CURVE_JSON

        with mock.patch.object(mod_train, "curve", faux_curve):
            with redirect_stdout(io.StringIO()):
                code = cli_main(["curve", "--fractions", "0.25", "0.9",
                                 "--annotation-dir", str(self.annotation_dir)])
        self.assertEqual(code, 0)
        self.assertEqual(fractions_recues["fractions"], [0.25, 0.9])
        self.assertEqual(fractions_recues["annotation_dir"], self.annotation_dir)

    def test_defauts_identiques_a_trainconfig(self):
        capture = {}

        def faux_train(cfg, annotation_dir, out_dir, sep=DEFAULT_SEP, now=None):
            capture["cfg"] = cfg
            return Path(out_dir) / "faux"

        with mock.patch.object(mod_train, "train", faux_train):
            with redirect_stdout(io.StringIO()):
                code = cli_main(["train", "--annotation-dir", str(self.annotation_dir)])
        self.assertEqual(code, 0)
        self.assertEqual(dataclasses.asdict(capture["cfg"]),
                         dataclasses.asdict(TrainConfig()))

    def test_aide_sans_torch(self):
        # ``--help`` construit l'analyseur sans import lourd : utilisable partout.
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
        for commande, option in (("train", "--fraction"), ("curve", "--fractions")):
            result = subprocess.run(
                [sys.executable, "-m", "fasopulse_training", commande, "--help"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(option, result.stdout)
            self.assertIn("--base-model", result.stdout)
            # R1/R2 : les nouvelles options sont documentées dans --help.
            self.assertIn("--device", result.stdout)
            self.assertIn("--fp16", result.stdout)


class _TokenizerEnregistreur:
    """Faux tokenizer : enregistre chaque appel, sans torch ni vocabulaire.

    Renvoie un dict minimal (ce que ``training`` et ``inference-api`` font de
    la valeur de retour n'est pas l'objet du test de parité).
    """

    def __init__(self) -> None:
        self.appels: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.appels.append((args, dict(kwargs)))
        return {"input_ids": [[0]]}


class PariteTokenisationTest(unittest.TestCase):
    """T11 §4.3.9 — entraînement et inférence encodent les paires à l'identique.

    ``train.tokenizer_contexts`` (T2) et ``fasopulse_inference.predictor.
    encoder_paires`` (T9) doivent produire **le même appel** au tokenizer :
    mêmes listes (contexte, cible) dans le même ordre, même ``truncation``,
    même ``max_length``, même ``padding``. Deux encodages différents entre
    l'entraînement et l'inférence sont un biais silencieux : ce test le
    verrouille (mutation : changer un seul mot-clé d'un côté le fait échouer).
    """

    def _encoder_paires(self):
        """Import **paresseux** de ``inference-api`` (service voisin, lecture seule)."""
        src = Path(__file__).resolve().parents[2] / "inference-api" / "src"
        if src.is_dir() and str(src) not in sys.path:
            sys.path.insert(0, str(src))
        try:
            from fasopulse_inference.predictor import encoder_paires
        except ImportError as exc:  # service absent ou dépendance manquante
            self.skipTest(
                "fasopulse_inference non importable "
                f"({exc.__class__.__name__}) : parité de tokenisation non vérifiée"
            )
            raise  # inatteignable, pour les analyseurs statiques
        return encoder_paires

    def test_appels_identiques(self):
        encoder_paires = self._encoder_paires()
        max_length = 128
        exemples = [
            Example("c1", "p1", "4", "Titre fictif A", "Commentaire fictif favorable.", 0, False, False),
            Example("c2", "p2", "5", "Titre fictif B", "Commentaire fictif très long. " * 40, 3, True, False),
        ]
        entrainement = _TokenizerEnregistreur()
        mod_train.tokenizer_contexts(entrainement, exemples, max_length)
        inference = _TokenizerEnregistreur()
        encoder_paires(inference, [(e.context, e.target) for e in exemples], max_length)

        self.assertEqual(len(entrainement.appels), 1, "un seul appel tokenizer par lot")
        self.assertEqual(len(inference.appels), 1, "un seul appel tokenizer par lot")
        args_train, kwargs_train = entrainement.appels[0]
        args_inf, kwargs_inf = inference.appels[0]

        # 1. mêmes paires, même ordre (deux listes parallèles)
        self.assertEqual(list(args_train), list(args_inf))
        self.assertEqual(list(args_train[0]), [e.context for e in exemples])
        self.assertEqual(list(args_train[1]), [e.target for e in exemples])
        # 2. mêmes mots-clés, mêmes valeurs
        self.assertEqual(kwargs_train, kwargs_inf)
        self.assertEqual(kwargs_train["truncation"], "longest_first")
        self.assertEqual(kwargs_train["max_length"], max_length)
        self.assertIs(kwargs_train["padding"], True)
        self.assertEqual(kwargs_train["return_tensors"], "pt")


if __name__ == "__main__":
    unittest.main()
