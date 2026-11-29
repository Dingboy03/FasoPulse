"""Tests du prédicteur : ``Prediction``, ``FakePredictor``, ``read_run_json``,
``load_predictor`` et l'absence d'import lourd (torch/transformers).

Le ``run.json`` de fixture est un faux au contrat de ``services/training``
(§5), écrit dans un dossier temporaire.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fasopulse_common import ModelInput, InputVersion

from fasopulse_inference import (
    FakePredictor,
    HFPredictor,
    LABELS,
    Prediction,
    RUN_JSON,
    load_predictor,
    read_run_json,
)
from fasopulse_inference.predictor import POIDS_SAFETENSORS

SRC_SERVICE = Path(__file__).resolve().parents[1] / "src"
SRC_COMMON = Path(__file__).resolve().parents[1].parent.parent / "libs" / "common" / "src"


def entree(texte: str, cible_version: str = "v1") -> ModelInput:
    """Une ``ModelInput`` d'essai (titre et texte inventés)."""
    return ModelInput(
        comment_id="c1",
        version=InputVersion(cible_version),
        context_parts=("Titre inventé",),
        target=texte,
    )


class PredictionTests(unittest.TestCase):
    """Enveloppe ``Prediction`` : contrats et refus (figés)."""

    def test_probas_et_position_minimales(self):
        p = Prediction(
            position="favorable",
            probs={"favorable": 0.7, "defavorable": 0.1, "neutre": 0.1, "hors_sujet": 0.1},
        )
        self.assertEqual(p.position, "favorable")
        self.assertIsNone(p.ironie)
        self.assertIsNone(p.toxique)

    def test_copie_renormalisee_somme_a_1(self):
        # La copie renormalisée par Prediction.probs somme à 1 (à 1e-12 près,
        # assertion ci-dessous) et la valeur d'origine reste quasi inchangée.
        # (La tolérance d'entrée 1e-6 est testée dans tests/test_correctifs_t9.py
        # avec un vrai softmax float32.)
        p = Prediction(
            position="neutre",
            probs={
                "favorable": 0.1,
                "defavorable": 0.1,
                "neutre": 0.7000000000000001,
                "hors_sujet": 0.1,
            },
        )
        self.assertAlmostEqual(sum(p.probs.values()), 1.0, delta=1e-12)
        self.assertAlmostEqual(p.probs["neutre"], 0.7000000000000001, delta=1e-12)

    def test_probas_somme_fausse_refusee(self):
        with self.assertRaises(ValueError) as ctx:
            Prediction(
                position="favorable",
                probs={"favorable": 0.8, "defavorable": 0.1, "neutre": 0.1, "hors_sujet": 0.1},
            )
        self.assertIn("somme", str(ctx.exception))

    def test_label_inconnu_refuse(self):
        with self.assertRaises(ValueError):
            Prediction(
                position="peut-être",
                probs={"favorable": 0.25, "defavorable": 0.25, "neutre": 0.25, "hors_sujet": 0.25},
            )

    def test_cle_manquante_refusee(self):
        with self.assertRaises(ValueError):
            Prediction(
                position="neutre",
                probs={"favorable": 0.4, "defavorable": 0.3, "neutre": 0.3},
            )

    def test_proba_auxiliaire_hors_borne_refusee(self):
        with self.assertRaises(ValueError):
            Prediction(
                position="neutre",
                probs={"favorable": 0.25, "defavorable": 0.25, "neutre": 0.25, "hors_sujet": 0.25},
                ironie=1.5,
            )

    def test_probas_copiees_immuables(self):
        probas = {"favorable": 0.7, "defavorable": 0.1, "neutre": 0.1, "hors_sujet": 0.1}
        p = Prediction(position="favorable", probs=probas)
        probas["favorable"] = 0.0
        # La copie renormalisée ne suit pas la mutation du mapping d'origine.
        self.assertAlmostEqual(p.probs["favorable"], 0.7, delta=1e-12)

    def test_objet_gele(self):
        p = Prediction(
            position="neutre",
            probs={"favorable": 0.25, "defavorable": 0.25, "neutre": 0.25, "hors_sujet": 0.25},
        )
        with self.assertRaises(Exception):
            p.position = "favorable"  # type: ignore[misc]


class FakePredictorTests(unittest.TestCase):
    """Règles de classement du prédicteur factice (déterministes)."""

    def setUp(self):
        self.predicteur = FakePredictor()

    def test_identite(self):
        self.assertEqual(self.predicteur.run_id, "fake")
        self.assertEqual(self.predicteur.version, "v1")
        self.assertEqual(self.predicteur.labels, LABELS)

    def test_mots_cles_favorable(self):
        p = self.predicteur.predict([entree("Bravo, entièrement d'accord avec la mesure")])[0]
        self.assertEqual(p.position, "favorable")

    def test_mots_cles_defavorable_avant_favorable(self):
        # « refuse » est contrôlé avant « d'accord ».
        p = self.predicteur.predict([entree("Jamais d'accord, je refuse ce projet")])[0]
        self.assertEqual(p.position, "defavorable")

    def test_mots_cles_hors_sujet_avant_les_autres(self):
        p = self.predicteur.predict([entree("Vente de forfaits, bravo la promo")])[0]
        self.assertEqual(p.position, "hors_sujet")

    def test_sans_mot_cle_neutre(self):
        p = self.predicteur.predict([entree("Quel est le calendrier des travaux ?")])[0]
        self.assertEqual(p.position, "neutre")

    def test_probas_somme_1_et_confiance_0_7(self):
        p = self.predicteur.predict([entree("Contre, absolument")])[0]
        self.assertAlmostEqual(sum(p.probs.values()), 1.0, delta=1e-9)
        self.assertAlmostEqual(max(p.probs.values()), 0.7, delta=1e-12)

    def test_ironie_et_toxique_detectes(self):
        p = self.predicteur.predict(
            [entree("Commentaire ironique avec une insulte"), entree("Bravo pour l'article")]
        )
        self.assertAlmostEqual(p[0].ironie, 0.85, delta=1e-12)
        self.assertAlmostEqual(p[0].toxique, 0.9, delta=1e-12)
        self.assertIsNone(p[1].ironie)
        self.assertIsNone(p[1].toxique)

    def test_deterministe_et_ordre_stable(self):
        entrees = [entree(" Voiture "), entree("Vente de forfaits"), entree("bravo")]
        un = self.predicteur.predict(entrees)
        deux = self.predicteur.predict(entrees)
        self.assertEqual(un, deux)

    def test_une_prediction_par_entree(self):
        sorties = self.predicteur.predict([entree("a"), entree("b"), entree("c")])
        self.assertEqual(len(sorties), 3)

    def test_version_inconnue_refusee(self):
        with self.assertRaises(ValueError):
            FakePredictor(version="v3")


class RunJsonTests(unittest.TestCase):
    """Lecture du contrat ``run.json`` de ``services/training`` (pur Python)."""

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.dossier = Path(cache.name)
        self.meta = {
            "run_id": "20261030-1200-v1-minuscule-f1.0",
            "base_model": "modele-minuscule",
            "version": "v1",
            "labels": list(LABELS),
            "context_separator": " | ",
            "max_length": 256,
            "config": {},
            "data": {},
            "val_metrics": {},
            "created_at": "2026-10-30T12:00:00+00:00",
        }

    def ecrire(self, contenu: object) -> None:
        (self.dossier / RUN_JSON).write_text(
            json.dumps(contenu, ensure_ascii=False), encoding="utf-8"
        )

    def test_lecture_complete(self):
        self.ecrire(self.meta)
        lu = read_run_json(self.dossier)
        self.assertEqual(lu["run_id"], self.meta["run_id"])
        self.assertEqual(lu["version"], "v1")
        self.assertEqual(tuple(lu["labels"]), LABELS)
        self.assertEqual(lu["context_separator"], " | ")
        self.assertEqual(lu["max_length"], 256)

    def test_fichier_absent(self):
        with self.assertRaises(FileNotFoundError):
            read_run_json(self.dossier / "nexistepas")

    def test_json_illisible(self):
        (self.dossier / RUN_JSON).write_text("{ coupée", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            read_run_json(self.dossier)
        self.assertIn("illisible", str(ctx.exception))

    def test_champ_manquant(self):
        faux = dict(self.meta)
        faux.pop("max_length")
        self.ecrire(faux)
        with self.assertRaises(ValueError) as ctx:
            read_run_json(self.dossier)
        self.assertIn("max_length", str(ctx.exception))

    def test_labels_desordonnes_refuses(self):
        faux = dict(self.meta)
        faux["labels"] = list(reversed(LABELS))
        self.ecrire(faux)
        with self.assertRaises(ValueError):
            read_run_json(self.dossier)


class LoadPredictorTests(unittest.TestCase):
    """``load_predictor`` : modes sans modèle et dossier sans extra."""

    def test_none_donner_fake(self):
        p = load_predictor(None)
        self.assertIsInstance(p, FakePredictor)
        self.assertEqual(p.run_id, "fake")
        self.assertEqual(p.version, "v1")

    def test_chaine_fake(self):
        self.assertIsInstance(load_predictor("fake"), FakePredictor)

    def test_chemin_fake(self):
        self.assertIsInstance(load_predictor(Path("fake")), FakePredictor)

    def test_dossier_sans_run_json(self):
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaises(FileNotFoundError):
                load_predictor(Path(cache))

    def test_dossier_sans_torch_leve_import_error(self):
        # transformers non installé (machine de test) → message explicite [model].
        try:
            import transformers  # noqa: F401
        except ImportError:
            passe = True
        else:
            passe = False
        if not passe:
            self.skipTest("transformers est installé : le message d'extra ne s'applique pas")
        with tempfile.TemporaryDirectory() as cache:
            dossier = Path(cache)
            (dossier / RUN_JSON).write_text(json.dumps({
                "run_id": "20261030-1200-v1-minuscule-f1.0",
                "version": "v1",
                "labels": list(LABELS),
                "context_separator": " | ",
                "max_length": 256,
            }), encoding="utf-8")
            # Poids factices : le contrôle safetensors passe, l'import échoue.
            (dossier / POIDS_SAFETENSORS).write_bytes(b"contenu factice")
            with self.assertRaises(ImportError) as ctx:
                load_predictor(dossier)
            self.assertIn("[model]", str(ctx.exception))


class ImportsSansTorchTests(unittest.TestCase):
    """Le service complet s'import et s'exécute sans torch ni transformers."""

    def verifier_sans_imports_lourds(self) -> subprocess.CompletedProcess:
        lignes = [
            "import sys",
            "class Interdit:",
            "    def find_spec(self, nom, chemin=None, cible=None):",
            "        if nom.split('.')[0] in ('torch', 'transformers'):",
            "            raise ImportError('blocage volontaire du test')",
            "        return None",
            "sys.meta_path.insert(0, Interdit())",
            f"sys.path.insert(0, {str(SRC_SERVICE)!r})",
            f"sys.path.insert(0, {str(SRC_COMMON)!r})",
            "from fasopulse_inference import FakePredictor, load_predictor, analyze",
            "res = analyze(FakePredictor(), 'titre inventé', [{'text': 'bravo pour ce travail inventé'}])",
            "assert res['total'] == 1, res",
            "assert load_predictor(None).run_id == 'fake'",
            "print('OK')",
        ]
        return subprocess.run(
            [sys.executable, "-c", "\n".join(lignes)],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_import_sans_torch(self):
        resultat = self.verifier_sans_imports_lourds()
        self.assertEqual(
            resultat.returncode,
            0,
            f"échec du sous-processus : {resultat.stderr}",
        )
        self.assertIn("OK", resultat.stdout)


class HFPredictorSourceTests(unittest.TestCase):
    """Inspecte la source : torch/transformers importés seulement dans les méthodes."""

    def test_imports_lourds_hors_entete_de_module(self):
        fichier = SRC_SERVICE / "fasopulse_inference" / "predictor.py"
        texte = fichier.read_text(encoding="utf-8")
        entete = texte.split("class HFPredictor")[0]
        # Avant la classe : aucun import torch/transformers (imports paresseux).
        self.assertNotIn("import torch", entete)
        self.assertNotIn("import transformers", entete)


if __name__ == "__main__":
    unittest.main()
