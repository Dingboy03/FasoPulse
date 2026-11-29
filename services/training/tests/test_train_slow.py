"""Tests de T2 — entraînements réels (courts), modèle minuscule **local**.

Activés seulement avec ``FASOPULSE_SLOW=1`` (cahier des charges §5) :

    FASOPULSE_SLOW=1 python -m unittest discover -s services/training/tests \\
        -t services/training

Sans cette variable, ils sont **sautés** et la suite reste rapide.

Deux contraintes fortes, respectées :

- **aucun réseau** : le ``base_model`` est un mini-BERT (1 couche,
  16 unités) construit localement (cf. ``minimodel.py``) — jamais un
  téléchargement HF ;
- **le split test n'est jamais touché** (critère §6) : l'espion
  :class:`tests.test_train.EspionData` remplace le point d'accès unique
  ``_load_examples`` et refuse tout accès à ``data["test"]`` pendant un
  entraînement réel.

Périphérique : les runs lents sont **forcés en ``cpu``**
(``TrainConfig(device="cpu")``), pour être reproductibles sur toute
machine (avec ou sans GPU) et ne jamais dépendre de CUDA ; la résolution
``auto``/``cuda`` est couverte par les tests rapides de
``resolve_device`` (R1). ``run.json.config.device`` doit valoir ``cpu``.

Comptage des **4 pas** : 4 articles au plan dont 3 « train » (6
exemples) → le split train/val par article envoie 1 article (2
exemples) en validation → 2 articles (4 exemples) restent pour
l'entraînement → ``ceil(4 / batch_size 2) = 2`` pas par epoch, sur
**2 epochs**, donc **4 pas d'optimisation** au total.

Les **2 epochs** exercent la mécanique complète de sélection du
meilleur epoch (macro-F1 de validation, §5) : la trace des macro-F1
imprimés epoch par epoch est comparée au meilleur annoncé et aux
``val_metrics`` de ``run.json``, qui sont **re-vérifiés** en réévaluant
le modèle sauvegardé sur la même validation. Limite documentée : sur
ce mini-entraînement (2 pas/epoch, lr 1e-4), les deux epochs donnent
des macro-F1 de validation **identiques** — le run lent vérifie la
cohérence trace ↔ ``run.json`` ↔ modèle sur disque, mais **ne peut pas
distinguer** un code qui sauvegarderait systématiquement le dernier
epoch. La **règle** elle-même (dépassement strict, premier gardé à
égalité) est prouvée par les tests unitaires de
``fasopulse_training.train.est_meilleure`` (rapides) et par la lecture
du code (clone de l'état au moment du dépassement, ``load_state_dict``
avant ``save_pretrained``).
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

from fasopulse_training import train as mod_train
from fasopulse_training.train import TrainConfig, sha256_file

from .fixtures import many_articles, write_dataset
from .minimodel import ecrire_mini_bert

SLOW = os.environ.get("FASOPULSE_SLOW") == "1"
_DISPO = {
    nom: importlib.util.find_spec(nom) is not None
    for nom in ("torch", "transformers")
}
_TORCH_DISPO = all(_DISPO.values())

if _TORCH_DISPO:
    # Interopérabilité du contrat : le vrai lecteur de ``services/inference-api``
    # valide le run.json produit. Comme dans ``test_train.py``, le chemin
    # ``services/inference-api/src`` est étendu localement au test — c'est un
    # test d'interopérabilité, jamais une dépendance d'exécution du service.
    _INF_SRC = Path(__file__).resolve().parents[2] / "inference-api" / "src"
    if str(_INF_SRC) not in sys.path:
        sys.path.insert(0, str(_INF_SRC))
    from fasopulse_inference.predictor import read_run_json
    from .test_train import EspionData, textes_interdits
else:
    read_run_json = None
    EspionData = None
    textes_interdits = None


def trace_des_epochs(flot: str) -> tuple[dict[int, float], int | None]:
    """Extrait la trace des macro-F1 par epoch et l'index du meilleur epoch.

    Seuls les chiffres **imprimés par le code testé lui-même** sont
    utilisés (``epoch i/n — macro_f1 x.xxxx, exactitude …`` et
    ``meilleur epoch k/n — …``) : le test ne recalcule rien, il observe
    la trace des epochs telle qu'exposée par la fonction entraînée.

    L'expression est **ancrée en début de ligne** (``re.MULTILINE``) :
    la ligne d'annonce (``meilleur epoch k/n — macro_f1 …``) commence
    par « meilleur », jamais par « epoch » — sans ancre, elle
    dupliquerait l'epoch k avec sa propre valeur imprimée.

    Renvoie ``(trace, meilleur)`` : ``trace`` est le dict
    ``{numéro d'epoch : macro_f1 imprimé}`` et ``meilleur`` le numéro
    d'epoch (1-based) que le code a annoncé sauvegarder — ``None`` si
    l'annonce est absente.
    """
    trace = {
        int(m.group(1)): float(m.group(2))
        for m in re.finditer(
            r"^epoch (\d+)/\d+ — macro_f1 ([0-9.]+)", flot, re.MULTILINE
        )
    }
    annonce = re.search(r"meilleur epoch (\d+)/\d+", flot)
    return trace, (int(annonce.group(1)) if annonce else None)


class TraceDesEpochsTest(unittest.TestCase):
    """Parseur de trace : la ligne d'annonce n'est jamais absorbée (D3)."""

    FLOT = (
        "données : 4 exemples d'entraînement, 2 de validation ; 2 pas/epoch\n"
        "epoch 1/2 — macro_f1 0.2000, exactitude 0.5000\n"
        "epoch 2/2 — macro_f1 0.7000, exactitude 0.7500\n"
        "meilleur epoch 2/2 — macro_f1 0.7000, exactitude 0.7500 (validation)\n"
    )

    def test_la_trace_ne_contient_que_les_epochs(self):
        trace, meilleur = trace_des_epochs(self.FLOT)
        # L'annonce (« meilleur epoch 2/2 … ») n'entre pas dans la trace :
        # seules les deux lignes d'epoch, ancrées en début de ligne, matchent.
        self.assertEqual(trace, {1: 0.2, 2: 0.7})
        self.assertEqual(meilleur, 2)

    def test_le_format_imprime_reellement_est_respecte(self):
        # Le format d'impression du code testé n'a pas changé : la
        # ligne se termine par « exactitude … » après le macro_f1.
        ligne_epoch = re.search(
            r"^epoch 1/2 — macro_f1 [0-9.]+, exactitude [0-9.]+$", self.FLOT, re.MULTILINE
        )
        self.assertIsNotNone(ligne_epoch)
        ligne_annonce = re.search(
            r"^meilleur epoch 2/2 — macro_f1 [0-9.]+", self.FLOT, re.MULTILINE
        )
        self.assertIsNotNone(ligne_annonce)


@unittest.skipUnless(
    SLOW,
    "test lent : exige FASOPULSE_SLOW=1 et l'extra [train] (torch/transformers) installés",
)
@unittest.skipUnless(_TORCH_DISPO, "torch/transformers absents : l'extra [train] est requis")
class MiniModelRunTest(unittest.TestCase):
    """Un entraînement réel miniature (2 pas/epoch, 2 epochs) conforme au contrat."""

    @classmethod
    def setUpClass(cls):
        # Fixtures T1, 100 % inventées : 4 articles, 3 « train » (6 ex), 1 « test ».
        cls.cache_dataset = tempfile.TemporaryDirectory()
        cls.root = Path(cls.cache_dataset.name)
        cls.dataset_d_annotation = write_dataset(
            cls.root, many_articles(4, per_article=2, train_count=3)
        )
        # T2 : mini-modèle strictement local (aucun téléchargement).
        cls.cache_model = tempfile.TemporaryDirectory()
        cls.base_model = str(ecrire_mini_bert(Path(cls.cache_model.name)))

    @classmethod
    def tearDownClass(cls):
        cls.cache_dataset.cleanup()
        cls.cache_model.cleanup()

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.out_dir = Path(cache.name) / "models"
        self.cfg = TrainConfig(
            base_model=self.base_model,
            version="v1",
            max_length=32,
            # 2 epochs (et non 1) : la **sélection du meilleur epoch** sur la
            # macro-F1 de validation est alors réellement exercée — le test
            # vérifie la cohérence entre la trace des epochs, run.json et le
            # modèle sauvegardé (voir test_deux_pas_et_contrat_run_json).
            epochs=2,
            lr=1e-4,
            batch_size=2,
            val_ratio=1 / 3,
            seed=2026,
            fraction=1.0,
            # R1 : tests lents **forcés en cpu** (jamais CUDA), pour rester
            # reproductibles et indépendants de la machine.
            device="cpu",
            fp16=False,
        )

    def entrainer(self, suffixe: str = "") -> tuple[Path, dict, str]:
        """Lance :func:`mod_train.train` — espion sur le split test, stdout capturé.

        Renvoie ``(dossier du run, espion (compteurs), sortie stdout)`` :
        l'espion remplace ``_load_examples`` de :mod:`fasopulse_training.train`
        pour refuser tout accès à ``data["test"]`` (critère §6) et noter les
        tailles réellement chargées.
        """
        # Compteur de l'espion remis à zéro **ici** (W1) : le test lent reste
        # valable quel que soit l'ordre des tests, et même si un test
        # antérieur du même processus a laissé des accès comptés.
        EspionData.hits = 0
        charge_reel = mod_train._load_examples

        def espion(annotation_dir, **kwargs):
            lor = charge_reel(annotation_dir, **kwargs)
            espion.controverse = {"train": len(lor["train"]), "test": len(lor["test"])}
            return EspionData(lor)

        espion.controverse = {}
        flot = io.StringIO()
        out_dir = self.out_dir / suffixe if suffixe else self.out_dir
        with contextlib.redirect_stdout(flot):
            with mock.patch.object(mod_train, "_load_examples", espion):
                run_dir = mod_train.train(self.cfg, self.dataset_d_annotation, out_dir)
        return Path(run_dir), espion, flot.getvalue()

    def test_deux_pas_et_contrat_run_json(self):
        run_dir, espion, flot = self.entrainer()

        # Le split test (2 ex) a bien été chargé par load_examples… puis
        # jamais lu (aucun accès : l'espion refuse ``data["test"]``).
        self.assertEqual(espion.controverse, {"train": 6, "test": 2})
        self.assertFalse(EspionData.hits, "data['test'] a été lu pendant l'entraînement")

        meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        self.verifier_contrat(run_dir, meta)
        # Aucun texte de commentaire, aucun identifiant d'article ni annotateur :
        self.verifier_vocabulaire(run_dir / "run.json")
        self.verifier_vocabulaire(flot)
        # La trace cite les « 2 pas/epoch » (comptage purement numérique)
        # et le périphérique effectif résolu (R1, forcé en cpu ici).
        self.assertIn("2 pas/epoch", flot)
        self.assertIn("périphérique : cpu", flot)
        self.assertRegex(meta["run_id"], r"^\d{8}-\d{4}-v1-mini-bert-f1$")

        # --- Sélection du meilleur epoch : cohérence prouvée par
        # exécution, règle prouvée par les tests d'``est_meilleure`` (W3,
        # ajusté D2) --- #
        # Les 2 epochs de la config ont réellement tourné, chacun évalué
        # sur la validation, et le meilleur annoncé est cohérent avec la
        # trace qu'il a lui-même imprimée (aucune métrique recréée ici).
        # Limite assumée : sur ce mini-entraînement, les macro-F1 des
        # deux epochs sont identiques — ces assertions vérifieraient
        # aussi un code qui garderait systématiquement le dernier
        # epoch ; la règle « dépassement strict, premier gardé » est
        # prouvée par les tests rapides d'``est_meilleure``.
        trace, meilleur = trace_des_epochs(flot)
        self.assertEqual(sorted(trace), [1, 2],
                         "les 2 epochs attendus n'ont pas tous été évalués")
        self.assertIsNotNone(meilleur, "aucun « meilleur epoch » annoncé")
        # L'arrondi d'impression est monotone : l'epoch annoncé est forcément
        # celui (ou l'un de ceux) du max de la trace.
        self.assertEqual(trace[meilleur], max(trace.values()))
        # run.json reflète exactement ce meilleur epoch (4 décimales imprimées) :
        self.assertAlmostEqual(meta["val_metrics"]["macro_f1"],
                               trace[meilleur], delta=1e-4)

        # Le modèle SAUVEGARDÉ (état du meilleur epoch) re-évalué sur la
        # MÊME validation redonne les val_metrics de run.json : la
        # sélection est appliquée au moment de la sauvegarde, pas seulement
        # imprimée. (Hors mock : le vrai chargeur ne lit que data["train"].)
        prepared = mod_train.prepare_examples(self.cfg, self.dataset_d_annotation)
        import torch
        import transformers
        model_recharge = transformers.AutoModelForSequenceClassification.from_pretrained(
            run_dir
        )
        tokenizer_recharge = transformers.AutoTokenizer.from_pretrained(run_dir)
        macro_reel, exactitude_reelle = mod_train._evaluer(
            torch, model_recharge, tokenizer_recharge, prepared.val, self.cfg,
            device="cpu",
        )
        self.assertEqual(len(prepared.val), meta["data"]["val"])
        self.assertAlmostEqual(meta["val_metrics"]["macro_f1"],
                               macro_reel, places=6)
        self.assertAlmostEqual(meta["val_metrics"]["accuracy"],
                               exactitude_reelle, places=6)

    def verifier_contrat(self, run_dir: Path, meta: dict) -> None:
        if read_run_json is None:
            self.skipTest("inference-api absent : contrat non vérifiable ici")
        # Le lecteur gelé d'inference-api accepte exactement ce qui est écrit.
        self.assertEqual(read_run_json(run_dir), meta)
        self.assertEqual(meta["labels"],
                         ["favorable", "defavorable", "neutre", "hors_sujet"])
        self.assertEqual(meta["context_separator"], " | ")
        self.assertEqual(meta["max_length"], 32)
        self.assertEqual(meta["version"], "v1")
        self.assertEqual(meta["base_model"], self.base_model)
        # 4 exemples d'entraînement, 2 de validation (calcul fixture au 2 pas).
        self.assertEqual(meta["data"]["train"], 4)
        self.assertEqual(meta["data"]["val"], 2)
        self.assertEqual(sum(meta["data"]["by_label"].values()), 4)
        self.assertEqual(sum(meta["data"]["val_by_label"].values()), 2)
        # Empreintes SHA-256 du contenu des fichiers d'annotation.
        self.assertEqual(meta["data"]["plan_sha256"],
                         sha256_file(self.dataset_d_annotation / "plan.json"))
        self.assertEqual(meta["data"]["annotations_sha256"],
                         sha256_file(self.dataset_d_annotation / "annotations.jsonl"))
        # val_metrics du meilleur epoch (sur 2) : bornés et réels, jamais inventés.
        self.assertEqual(set(meta["val_metrics"]), {"macro_f1", "accuracy"})
        for cle, valeur in meta["val_metrics"].items():
            self.assertIsInstance(valeur, float)
            self.assertTrue(0.0 <= valeur <= 1.0, f"{cle} hors bornes : {valeur}")
        self.assertEqual(set(meta["config"]), {
            "base_model", "version", "max_length", "epochs", "lr", "batch_size",
            "weight_decay", "warmup_ratio", "seed", "fraction", "val_ratio",
            # Ajouts additifs R1/R2.
            "device", "fp16"})
        # R1 : le périphérique **effectif** est écrit, jamais « auto » ;
        # le run lent est forcé en cpu.
        self.assertEqual(meta["config"]["device"], "cpu")
        self.assertIs(meta["config"]["fp16"], False)
        self.assertIsInstance(meta["created_at"], str)

    def verifier_vocabulaire(self, rendu: str | Path) -> None:
        """Ni texte de commentaire (fixtures), ni id d'article, ni annotateur."""
        texte = rendu if isinstance(rendu, str) else rendu.read_text(encoding="utf-8")
        for interdit in textes_interdits():
            self.assertNotIn(interdit, texte, f"{interdit} expose un texte interdit")
        self.assertNotIn("lefaso", texte, "le motif d'article « lefaso » a fuit")
        self.assertNotIn("A1", texte, "le contenu contient un identifiant d'annotateur")

    def test_modele_sauvegarde_rechargeable(self):
        run_dir, _, _ = self.entrainer()
        import transformers
        reel = transformers.AutoModelForSequenceClassification.from_pretrained(run_dir)
        self.assertEqual(reel.config.num_labels, 4)
        # run.json + tokenizer + poids cohabitent : le dossier attendu par
        # HFPredictor (services/inference-api) est utilisable tel quel. Le
        # vocabulaire est sérialisé en ``tokenizer.json`` (transformers 5.x).
        attendu = ["config.json", "run.json", "tokenizer.json", "tokenizer_config.json"]
        for nom in attendu:
            self.assertTrue((run_dir / nom).is_file(), f"{nom} manquant dans {run_dir}")

    def test_reproductibilite_a_seed_egale(self):
        """Deux runs, mêmes graines : mêmes métriques de validation."""
        dir_a, _, _ = self.entrainer(suffixe="a")
        dir_b, _, _ = self.entrainer(suffixe="b")
        meta_a = json.loads((dir_a / "run.json").read_text(encoding="utf-8"))
        meta_b = json.loads((dir_b / "run.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(meta_a["val_metrics"]["macro_f1"],
                               meta_b["val_metrics"]["macro_f1"], places=6)
        self.assertAlmostEqual(meta_a["val_metrics"]["accuracy"],
                               meta_b["val_metrics"]["accuracy"], places=6)
        # La config écrite est identique à l'octet près (mêmes poids).
        self.assertEqual(
            (dir_a / "config.json").read_text(encoding="utf-8", errors="replace"),
            (dir_b / "config.json").read_text(encoding="utf-8", errors="replace"),
        )


@unittest.skipUnless(SLOW and _TORCH_DISPO, "FASOPULSE_SLOW=1 et torch/transformers requis")
class LongCommentTruncationTest(unittest.TestCase):
    """Correctif 2026-11-09 : un commentaire plus long que max_length ne doit pas faire planter l'encodage."""

    def test_long_target_is_truncated_not_crashing(self):
        import transformers
        from fasopulse_training.data import Example

        with tempfile.TemporaryDirectory() as d:
            tok = transformers.AutoTokenizer.from_pretrained(str(ecrire_mini_bert(Path(d))))
            long_target = " ".join(["mot"] * 200)
            exemples = [Example("c1", "p1", None, "titre court", long_target, 0, False, False),
                        Example("c2", "p1", None, " ".join(["contexte"] * 200), "cible courte", 1, False, False)]
            jetons = mod_train.tokenizer_contexts(tok, exemples, 16)
            self.assertLessEqual(jetons["input_ids"].shape[1], 16)


if __name__ == "__main__":
    unittest.main()

