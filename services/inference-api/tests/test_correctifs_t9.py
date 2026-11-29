"""Tests des correctifs T9 (inspection du 2026-11-13), sans torch ni réseau.

Quatre points, chacun avec au moins un test qui échouait avant le correctif :

1. ``_valider_probas`` : tolérance de somme ``1e-6`` puis renormalisation ;
   une sortie softmax réaliste en float32 (écart ~1e-7) est acceptée et
   ressort à 1 à ``1e-12`` près ; une somme de 0,99 reste refusée ;
2. ``HFPredictor`` exige ``model.safetensors`` **avant** tout import lourd
   (erreur claire en français, code 2 côté CLI) ;
3. ``encoder_paires`` : un seul appel tokenizer sur deux listes, avec
   ``truncation="longest_first"`` — et ``HFPredictor.predict`` l'utilise ;
4. documentation : ``longest_first`` décrit honnêtement (un très long
   commentaire peut être tronqué).

Tous les textes et identifiants sont inventés. Aucun fichier de ``data/``
n'est lu, aucune adresse e-mail n'est utilisée.
"""
import contextlib
import io
import json
import math
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from fasopulse_common import InputVersion, ModelInput

from fasopulse_inference import HFPredictor, LABELS, Prediction, RUN_JSON
from fasopulse_inference.cli import main

CHEMIN_README = Path(__file__).resolve().parents[1] / "README.md"

META_VALIDE = {
    "run_id": "20261113-1200-v1-essai-f0.5",
    "version": "v1",
    "labels": list(LABELS),
    "context_separator": " | ",
    "max_length": 64,
}


def ecrire_run_json(dossier: Path) -> None:
    """Écrit un ``run.json`` minimal mais valide (contrat de training §5)."""
    (dossier / RUN_JSON).write_text(
        json.dumps(META_VALIDE, ensure_ascii=False), encoding="utf-8"
    )


def entree(texte: str) -> ModelInput:
    """Une ``ModelInput`` d'essai (titre et texte inventés)."""
    return ModelInput(
        comment_id="c1",
        version=InputVersion.V1,
        context_parts=("Titre inventé",),
        target=texte,
    )


# --------------------------------------------------------------------------- #
# Point 1 — probabilités float32 : tolérance 1e-6 puis renormalisation
# --------------------------------------------------------------------------- #
class ProbabilitesFloat32Tests(unittest.TestCase):
    """``Prediction`` accepte un softmax float32 réel et renormalise à 1."""

    @staticmethod
    def _float32(valeur: float) -> float:
        """Arrondit un flottant à la précision float32 (comme un tenseur)."""
        return struct.unpack("f", struct.pack("f", valeur))[0]

    def _softmax_float32(self, logits: list[float]) -> list[float]:
        """Reproduit un softmax calculé en float32 (exp, somme, division).

        C'est l'ordre de grandeur réel d'une sortie ``torch.softmax`` en
        float32 : la somme des quatre probabilités s'écarte de 1 d'environ
        1e-7 sans que rien ne soit anormal.
        """
        maximum = max(logits)
        exps = [self._float32(math.exp(self._float32(x) - maximum)) for x in logits]
        total = self._float32(sum(exps))
        return [self._float32(valeur / total) for valeur in exps]

    def test_float32_somme_a_1e_7_acceptee_puis_renormalisee(self):
        probas = self._softmax_float32([1.2, -0.4, 0.7, 0.1])
        ecart = abs(sum(probas) - 1.0)
        # Écart ~7e-8 : refusé par l'ancienne tolérance (1e-9), accepté par 1e-6.
        self.assertGreater(ecart, 1e-9)
        self.assertLess(ecart, 1e-6)

        prediction = Prediction(position="favorable", probs=dict(zip(LABELS, probas)))

        # Renormalisation : la somme ressort à 1 à 1e-12 près.
        self.assertAlmostEqual(sum(prediction.probs.values()), 1.0, delta=1e-12)
        total = sum(probas)
        for label, valeur in zip(LABELS, probas):
            self.assertAlmostEqual(prediction.probs[label], valeur / total, delta=1e-15)

    def test_somme_099_refusee(self):
        with self.assertRaises(ValueError) as ctx:
            Prediction(
                position="neutre",
                probs={
                    "favorable": 0.25,
                    "defavorable": 0.25,
                    "neutre": 0.25,
                    "hors_sujet": 0.24,
                },
            )
        self.assertIn("somme", str(ctx.exception))


# --------------------------------------------------------------------------- #
# Point 2 — model.safetensors requis avant tout chargement
# --------------------------------------------------------------------------- #
class SafetensorsTests(unittest.TestCase):
    """Contrôles en pur Python, avant l'import de torch/transformers."""

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.dossier = Path(cache.name)

    def test_run_json_absent_controle_avant_safetensors(self):
        # Ni run.json ni model.safetensors : le premier contrôle est run.json.
        with self.assertRaises(FileNotFoundError) as ctx:
            HFPredictor(self.dossier)
        self.assertIn(RUN_JSON, str(ctx.exception))
        self.assertNotIn("model.safetensors", str(ctx.exception))

    def test_safetensors_absent_apres_run_json_valide(self):
        ecrire_run_json(self.dossier)
        with self.assertRaises(FileNotFoundError) as ctx:
            HFPredictor(self.dossier)
        message = str(ctx.exception)
        self.assertIn("model.safetensors", message)
        # Message clair en français, sans texte de commentaire.
        self.assertIn("dossier du modèle", message)

    def test_controle_avant_import_lourd(self):
        # torch/transformers bloqués : si l'import venait avant le contrôle,
        # on obtiendrait ImportError (« extra [model] ») et non FileNotFoundError.
        ecrire_run_json(self.dossier)
        with mock.patch.dict(sys.modules, {"torch": None, "transformers": None}):
            with self.assertRaises(FileNotFoundError) as ctx:
                HFPredictor(self.dossier)
        self.assertIn("model.safetensors", str(ctx.exception))

    def test_safetensors_present_puis_import_lourd(self):
        ecrire_run_json(self.dossier)
        # Fichier factice : il n'est jamais lu dans ce test (import bloqué).
        (self.dossier / "model.safetensors").write_bytes(b"contenu factice")
        with mock.patch.dict(sys.modules, {"torch": None, "transformers": None}):
            with self.assertRaises(ImportError) as ctx:
                HFPredictor(self.dossier)
        self.assertIn("[model]", str(ctx.exception))

    def test_cli_dossier_sans_safetensors_code_2(self):
        ecrire_run_json(self.dossier)
        erreurs = io.StringIO()
        with contextlib.redirect_stderr(erreurs):
            code = main(["serve", "--model", str(self.dossier)])
        self.assertEqual(code, 2)
        self.assertIn("model.safetensors", erreurs.getvalue())


class FauxModeleEntrainable:
    """Modèle minimal pour ``HFPredictor.__init__`` : ``to`` puis ``eval``."""

    def __init__(self) -> None:
        self.eval_appele = False

    def to(self, peripherique):
        return self

    def eval(self):
        self.eval_appele = True
        return self


def faux_module_transformers(journal: dict) -> types.ModuleType:
    """Faux ``transformers`` qui enregistre les appels ``from_pretrained``."""
    module = types.ModuleType("transformers")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(nom, **options):
            journal["tokenizer"] = (nom, dict(options))
            return FauxTokenizer()

    class AutoModelForSequenceClassification:
        @staticmethod
        def from_pretrained(nom, **options):
            journal["modele"] = (nom, dict(options))
            return FauxModeleEntrainable()

    module.AutoTokenizer = AutoTokenizer
    module.AutoModelForSequenceClassification = AutoModelForSequenceClassification
    return module


class SafetensorsChargementTests(unittest.TestCase):
    """Le chargement effectif passe ``use_safetensors=True`` (faux modules)."""

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.dossier = Path(cache.name)
        ecrire_run_json(self.dossier)
        (self.dossier / "model.safetensors").write_bytes(b"contenu factice")

    def test_from_pretrained_recoit_use_safetensors_true(self):
        journal: dict = {}
        faux_transformers = faux_module_transformers(journal)
        faux_torch = types.ModuleType("torch")
        faux_torch.device = lambda nom: nom

        with mock.patch.dict(
            sys.modules, {"torch": faux_torch, "transformers": faux_transformers}
        ):
            predicteur = HFPredictor(self.dossier)

        nom_tokenizer, _ = journal["tokenizer"]
        nom_modele, options_modele = journal["modele"]
        self.assertEqual(nom_tokenizer, str(self.dossier))
        self.assertEqual(nom_modele, str(self.dossier))
        # Garde-fou : sans cet argument, le test doit échouer (mutation vérifiée).
        self.assertIs(options_modele.get("use_safetensors"), True)
        self.assertEqual(predicteur.run_id, META_VALIDE["run_id"])


# --------------------------------------------------------------------------- #
# Point 3 — encoder_paires : un appel, deux listes, options exactes
# --------------------------------------------------------------------------- #
class FauxTokenizer:
    """Faux tokenizer qui enregistre chaque appel (aucun torch)."""

    def __init__(self) -> None:
        self.appels: list[tuple[object, object, dict]] = []

    def __call__(self, contextes, cibles, **options):
        self.appels.append((contextes, cibles, dict(options)))
        return {"input_ids": FauxTenseur(list(range(len(contextes))))}


class EncoderPairesTests(unittest.TestCase):
    """Fonction pure de module : un seul appel tokenizer, options figées."""

    def setUp(self):
        from fasopulse_inference.predictor import encoder_paires  # import tardif

        self.encoder_paires = encoder_paires

    def test_appel_unique_deux_listes_et_options(self):
        tokenizer = FauxTokenizer()
        paires = [
            ("Titre inventé", "Premier commentaire"),
            ("Titre inventé | parent inventé", "Réponse inventée"),
        ]
        resultat = self.encoder_paires(tokenizer, paires, 96)

        self.assertEqual(len(tokenizer.appels), 1)
        contextes, cibles, options = tokenizer.appels[0]
        self.assertIsInstance(contextes, list)
        self.assertIsInstance(cibles, list)
        self.assertEqual(contextes, ["Titre inventé", "Titre inventé | parent inventé"])
        self.assertEqual(cibles, ["Premier commentaire", "Réponse inventée"])
        self.assertEqual(
            options,
            {
                "truncation": "longest_first",
                "max_length": 96,
                "padding": True,
                "return_tensors": "pt",
            },
        )
        self.assertEqual(resultat["input_ids"].tolist(), [0, 1])

    def test_generateur_materialise_deux_listes_completes(self):
        # Un générateur ne se parcourt qu'une fois : sans matérialisation,
        # « cibles » serait vide (c'est la régression que ce test garde).
        tokenizer = FauxTokenizer()

        def paires():
            yield ("Titre inventé", "Premier commentaire")
            yield ("Titre inventé | parent inventé", "Réponse inventée")

        self.encoder_paires(tokenizer, paires(), 64)

        self.assertEqual(len(tokenizer.appels), 1)
        contextes, cibles, options = tokenizer.appels[0]
        self.assertEqual(contextes, ["Titre inventé", "Titre inventé | parent inventé"])
        self.assertEqual(cibles, ["Premier commentaire", "Réponse inventée"])
        self.assertEqual(options["truncation"], "longest_first")


class FauxTenseur:
    """Tenseur minimal : ``to``, ``double``, ``tolist``."""

    def __init__(self, valeurs) -> None:
        self.valeurs = valeurs

    def to(self, peripherique):
        return self

    def double(self):
        return self

    def tolist(self):
        return self.valeurs


class FauxModele:
    """Modèle minimal : ``logits`` de forme (1, 4)."""

    def __call__(self, **jetons):
        return types.SimpleNamespace(logits=FauxTenseur([0.0, 0.0, 0.0, 0.0]))


def faux_module_torch():
    """Faux module ``torch`` (aucun torch réel) pour ``HFPredictor.predict``."""
    module = types.ModuleType("torch")
    module.inference_mode = lambda: contextlib.nullcontext()
    module.softmax = lambda tenseur, dim: FauxTenseur([[0.6, 0.2, 0.1, 0.1]])
    return module


class HFPredictorEncoderPairesTests(unittest.TestCase):
    """``HFPredictor.predict`` délègue bien à ``encoder_paires``."""

    def test_predict_utilise_encoder_paires(self):
        import fasopulse_inference.predictor as module_predicteur

        tokenizer = FauxTokenizer()
        predicteur = HFPredictor.__new__(HFPredictor)
        predicteur._tokenizer = tokenizer
        predicteur._model = FauxModele()
        predicteur._batch = 32
        predicteur._device = "cpu"
        predicteur.context_separator = " | "
        predicteur.max_length = 64
        predicteur.labels = LABELS

        paires_vues: list[list[tuple[str, str]]] = []
        vraie = module_predicteur.encoder_paires

        def espion(tokenizer_arg, paires, max_length):
            paires_vues.append(list(paires))
            return vraie(tokenizer_arg, paires, max_length)

        with mock.patch.dict(sys.modules, {"torch": faux_module_torch()}):
            with mock.patch.object(module_predicteur, "encoder_paires", side_effect=espion):
                sorties = predicteur.predict([entree("Premier commentaire")])

        self.assertEqual(paires_vues, [[("Titre inventé", "Premier commentaire")]])
        self.assertEqual(len(tokenizer.appels), 1)
        self.assertEqual(
            tokenizer.appels[0][2]["truncation"], "longest_first"
        )
        self.assertEqual(len(sorties), 1)


class TenseurEnregistreur:
    """Tenseur factice qui note ``double()`` et le marqueur « double »."""

    def __init__(self, valeurs, journal, est_double: bool = False) -> None:
        self.valeurs = valeurs
        self.journal = journal
        self.est_double = est_double

    def to(self, peripherique):
        return self

    def double(self):
        self.journal.append("double")
        return TenseurEnregistreur(self.valeurs, self.journal, est_double=True)

    def tolist(self):
        return self.valeurs


class FauxModeleLogits:
    """Modèle minimal renvoyant des logits enregistreurs (forme (1, 4))."""

    def __init__(self, journal) -> None:
        self.journal = journal

    def __call__(self, **jetons):
        return types.SimpleNamespace(
            logits=TenseurEnregistreur([0.0, 0.0, 0.0, 0.0], self.journal)
        )


class SoftmaxFloat64Tests(unittest.TestCase):
    """``predict`` passe un tenseur double à softmax et ne renormalise plus."""

    def test_softmax_recoit_un_double_et_les_valeurs_brutes(self):
        import fasopulse_inference.predictor as module_predicteur

        journal: list = []
        # Somme 1,0000001 : dans la tolérance 1e-6, mais une renormalisation
        # dans predict diviserait visiblement ces valeurs.
        probas_factices = [0.6000001, 0.2, 0.1, 0.1]
        faux_torch = types.ModuleType("torch")
        faux_torch.inference_mode = lambda: contextlib.nullcontext()

        def softmax(tenseur, dim):
            journal.append(("softmax", tenseur.est_double, dim))
            return TenseurEnregistreur([probas_factices], journal)

        faux_torch.softmax = softmax

        predicteur = HFPredictor.__new__(HFPredictor)
        predicteur._tokenizer = FauxTokenizer()
        predicteur._model = FauxModeleLogits(journal)
        predicteur._batch = 32
        predicteur._device = "cpu"
        predicteur.context_separator = " | "
        predicteur.max_length = 64
        predicteur.labels = LABELS

        recus: list[dict] = []
        vraie = module_predicteur._valider_probas

        def espion(probas):
            recus.append(dict(probas))
            return vraie(probas)

        with mock.patch.dict(sys.modules, {"torch": faux_torch}):
            with mock.patch.object(module_predicteur, "_valider_probas", side_effect=espion):
                sorties = predicteur.predict([entree("Premier commentaire")])

        # Le tenseur reçu par softmax est bien issu de .double().
        self.assertIn("double", journal)
        self.assertIn(("softmax", True, -1), journal)
        # Les valeurs du softmax arrivent brutes à _valider_probas : predict
        # ne divise pas par la somme (une seconde renormalisation serait un écart
        # d'environ 6e-8, très au-delà de 1e-15).
        self.assertEqual(len(recus), 1)
        self.assertAlmostEqual(recus[0]["favorable"], 0.6000001, delta=1e-15)
        # La somme à 1 vient de _valider_probas.
        self.assertAlmostEqual(sum(sorties[0].probs.values()), 1.0, delta=1e-12)


# --------------------------------------------------------------------------- #
# Point 4 — documentation honnête sur longest_first
# --------------------------------------------------------------------------- #
class DocumentationTroncatureTests(unittest.TestCase):
    """La docstring et le README ne prétendent plus que le commentaire est intact."""

    def test_docstring_hf_predictor_decrit_la_partie_la_plus_longue(self):
        doc = HFPredictor.__doc__ or ""
        self.assertIn("longest_first", doc)
        self.assertIn("la plus longue", doc)
        self.assertIn("tronqué", doc)
        # L'ancienne affirmation inverse est retirée.
        for trompeur in (
            "le contexte est tronqué **avant** le commentaire",
            "jamais tronqué",
            "gardé intact",
        ):
            self.assertNotIn(trompeur, doc)

    def test_readme_dit_qu_un_commentaire_peut_etre_tronque(self):
        texte = CHEMIN_README.read_text(encoding="utf-8")
        # Les retours à la ligne du Markdown ne changent pas le sens.
        texte = " ".join(texte.split())
        self.assertIn("un très long commentaire peut être tronqué", texte)
        for trompeur in ("jamais tronqué", "gardé intact"):
            self.assertNotIn(trompeur, texte)


if __name__ == "__main__":
    unittest.main()
