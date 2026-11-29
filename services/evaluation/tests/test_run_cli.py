"""Tests de :mod:`fasopulse_evaluation.run` et de la CLI — calculs faits à la main.

Jeu de données (``fixtures.eval_dataset``), split test, et
``FakePredictor`` (mots déclencheurs de ``services/inference-api``) :

- gold  : (favorable, neutre, defavorable, favorable), avec toxique sur
  ``lefaso:6:c1`` et ironie sur ``lefaso:6:c2`` ;
- prédit (règles de ``FakePredictor``, premier mot-clé trouvé) :
  (« Bravo. » → favorable ; « Jamais. » → defavorable (mot-clé
  « jamais ») ; « Insulte contre. » → defavorable + toxique 0,9 ;
  « Ironique publicité. » → hors_sujet (mot-clé « publicité ») +
  ironie 0,85).

Valeurs attendues (calculées à la main ; rappel : ``evaluate`` arrondit à
4 décimales, les ``assertAlmostEqual`` ``delta=1e-4`` en tiennent compte) :

- confusion = [[1,0,0,1],[0,1,0,0],[0,1,0,0],[0,0,0,0]] ;
- exactitude 2/4 = 0,5 ; macro-F1 = (2/3 + 2/3 + 0)/3 = 4/9 ;
- par classe : fav (p 1, r 1/2, F1 2/3), def (p 1/2, r 1, F1 2/3),
  neutre (p None, r 0, F1 0), hors_sujet (support 0, p 0, r None, F1 0) ;
- distribution « all » : MAE 25,00 par article, moyenne 25,00, max moyen
  50,00 ; « on_topic » (proportions **renormalisées** sur les 3 positions
  d'avis) : MAE 100/3 pour chaque article, moyenne 100/3, max moyen 50,00 ;
- ironie_f1 = toxique_f1 = 1,0 ;
- macro-F1 des tirages du bootstrap (rééchantillonnage des articles avec
  remise) : 5 pur ou 6 pur → 1/2 ; 5+6 → 4/9 ;
  IC 95 % = [4/9, 1/2], figé par graine 2026.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fasopulse_evaluation.baselines import RandomPredictor
from fasopulse_evaluation.run import (
    CHAMPS_METRICS, build_inputs, build_report, evaluate, write_outputs,
)
from fasopulse_inference.predictor import FakePredictor, ModelInput, Prediction

from .fixtures import (
    exemple_simple, write_accord, write_eval_dataset,
    write_eval_dataset_train_deux_labels,
)

TEST_IDS = {"lefaso:5:c1", "lefaso:5:c2", "lefaso:6:c1", "lefaso:6:c2"}
TRAIN_IDS = {"lefaso:1:c1"}
TEXTES = ["Bravo.", "Jamais.", "Insulte contre.", "Ironique publicité."]
LABELS_PLEINS = ("favorable", "defavorable", "neutre", "hors_sujet")


def _quantile(valeurs_triees: list[float], q: float) -> float:
    """Quantile ``q`` d'une série triée (interpolation linéaire).

    Formule recopiée dans le test pour qu'il recalcule l'intervalle **sans**
    dépendre de ``fasopulse_evaluation.metrics`` (le test doit pouvoir
    contredire l'implémentation) ; même règle que ``metrics.bootstrap_ci``.
    """
    position = q * (len(valeurs_triees) - 1)
    bas = int(position)
    haut = min(bas + 1, len(valeurs_triees) - 1)
    if bas == haut:
        return valeurs_triees[bas]
    return valeurs_triees[bas] + (valeurs_triees[haut] - valeurs_triees[bas]) * (position - bas)


def _ic_articles_attendu(mae_par_article: dict[str, float], n: int, seed: int,
                         alpha: float = 0.05) -> tuple[float, float]:
    """IC 95 % du MAE recalculé **à la main**, par rééchantillonnage des ARTICLES.

    Même procédure que ``metrics.bootstrap_ci`` : articles triés, ``n`` tirages
    de ``k`` articles **avec remise** (``k`` = nombre d'articles), puis
    quantiles ``alpha/2`` / ``1 − alpha/2``. Le résultat ne dépend que des MAE
    par article (valeurs calculées à la main dans le test), jamais des
    commentaires : c'est ce qui distingue un bootstrap par article d'un
    bootstrap par commentaire.
    """
    articles = sorted(mae_par_article)
    rng = random.Random(seed)
    valeurs: list[float] = []
    for _ in range(n):
        tirage = rng.choices(articles, k=len(articles))
        valeurs.append(sum(mae_par_article[post_id] for post_id in tirage) / len(tirage))
    valeurs.sort()
    return _quantile(valeurs, alpha / 2), _quantile(valeurs, 1.0 - alpha / 2)


class Espion:
    """Predictor-espion : enregistre ce qu'on lui montre, prédit uniformément."""

    run_id = "espion"
    version = "v1"

    def __init__(self) -> None:
        self.vus: list[str] = []
        self.tailles: list[int] = []

    def predict(self, inputs):
        self.vus.extend(entree.comment_id for entree in inputs)
        self.tailles.append(len(inputs))
        probas = {label: 0.25 for label in LABELS_PLEINS}
        return [Prediction(position="favorable", probs=dict(probas)) for _ in inputs]


class SansDrapeau:
    """Predictor sans aucune probabilité ironie / toxique (champs à None)."""

    run_id = "sans-drapeau"
    version = "v1"

    def predict(self, inputs):
        probas = {label: 0.25 for label in LABELS_PLEINS}
        return [Prediction(position="favorable", probs=dict(probas)) for _ in inputs]


class DemiThreshold:
    """Probabilité d'ironie exactement 0,5 pour tout le monde (seuil inclus)."""

    run_id = "demi"
    version = "v1"

    _probas = {"favorable": 0.5, "neutre": 0.25, "defavorable": 0.125, "hors_sujet": 0.125}

    def predict(self, inputs):
        return [
            Prediction(position="favorable", probs=dict(self._probas), ironie=0.5)
            for _ in inputs
        ]


class ProbaBornee:
    """Proba de drapeaux (ironie, toxique) aux **bornes** 0,0 ou 1,0 exactement.

    Prédicteur ad hoc pour figer le comportement de ``binary_f1``/``evaluate``
    aux bornes des probabilités ; la position reste constante (favorable, chaque
    proba somme à 1.0), elle n'influence pas les drapeaux.
    """

    run_id = "bornes"
    version = "v1"

    _probas = {"favorable": 0.7, "neutre": 0.1, "defavorable": 0.1, "hors_sujet": 0.1}

    def __init__(self, valeur: float) -> None:
        self.valeur = valeur

    def predict(self, inputs):
        return [
            Prediction(
                position="favorable",
                probs=dict(self._probas),
                ironie=self.valeur,
                toxique=self.valeur,
            )
            for _ in inputs
        ]


class ProbaParCommentaire:
    """Prédicteur à probabilités imposées par identifiant de commentaire (T12).

    La position vaut l'argument du maximum : les jeux de test ci-dessous n'ont
    pas d'égalité, la position est donc sans ambiguïté.
    """

    run_id = "probabilites"
    version = "v1"

    def __init__(self, probas: dict[str, dict[str, float]]) -> None:
        self.probas = probas

    def predict(self, inputs):
        sorties = []
        for entree in inputs:
            probas = self.probas[entree.comment_id]
            position = max(LABELS_PLEINS, key=lambda label: probas[label])
            sorties.append(Prediction(position=position, probs=dict(probas)))
        return sorties


class ReconstruireInputsTest(unittest.TestCase):
    def test_v1_reconstruction_exacte(self):
        # exemple au duck-typing de Example (champs utilisés par build_inputs)
        exemple = type(
            "Ex", (), {"comment_id": "lefaso:5:c1", "post_id": "lefaso:5",
                       "context": "Titre fictif E", "target": "Bravo."}
        )()
        entrees = build_inputs([exemple], "v1")
        self.assertEqual(
            entrees[0], ModelInput("lefaso:5:c1", "v1", ("Titre fictif E",), "Bravo.")
        )
        # v1 : la paire de séquences du tokenizer est exactement celle de T1
        self.assertEqual(entrees[0].context(" | "), "Titre fictif E")

    def test_v2_conserve_le_texte_joint_comme_une_seule_sequence(self):
        exemple = type(
            "Ex", (), {"comment_id": "c", "post_id": "p",
                       "context": "Titre | Parent", "target": "Cible"}
        )()
        entree = build_inputs([exemple], "v2")[0]
        # v2 : le titre et le parent ne sont pas séparables à partir de la
        # seule chaîne jointe — le texte est conservé tel quel, une séquence ;
        # biais de troncature documenté dans l'en-tête de run.py
        self.assertEqual(entree.context_parts, ("Titre | Parent",))
        self.assertEqual(entree.context(" | "), "Titre | Parent")
        self.assertEqual(entree.version.value, "v2")


class EvaluateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        annotation_dir = write_eval_dataset(Path(cls._tmp.name))
        from fasopulse_training.data import load_examples

        cls.data = load_examples(annotation_dir)
        cls.test = cls.data["test"]
        cls.train = cls.data["train"]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_evalue_les_metriques_calculees_a_la_main(self):
        metrics = evaluate(FakePredictor(), self.test)
        self.assertEqual(tuple(metrics), CHAMPS_METRICS)
        self.assertEqual(metrics["run_id"], "fake")
        self.assertEqual(metrics["version"], "v1")
        self.assertEqual(metrics["n_comments"], 4)
        self.assertEqual(metrics["n_articles"], 2)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 4 / 9, delta=1e-4)
        self.assertEqual(
            metrics["confusion"],
            [[1, 0, 0, 1], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]],
        )
        # par classe (arrondi : delta 1e-4)
        classes = metrics["per_class"]
        self.assertEqual(classes["favorable"]["precision"], 1.0)
        self.assertEqual(classes["favorable"]["recall"], 0.5)
        self.assertAlmostEqual(classes["favorable"]["f1"], 2 / 3, delta=1e-4)
        self.assertEqual(classes["favorable"]["support"], 2)
        self.assertEqual(classes["defavorable"]["precision"], 0.5)
        self.assertEqual(classes["defavorable"]["recall"], 1.0)
        self.assertAlmostEqual(classes["defavorable"]["f1"], 2 / 3, delta=1e-4)
        self.assertEqual(classes["defavorable"]["support"], 1)
        self.assertIsNone(classes["neutre"]["precision"])
        self.assertEqual(classes["neutre"]["recall"], 0.0)
        self.assertEqual(classes["neutre"]["f1"], 0.0)
        self.assertEqual(classes["hors_sujet"]["support"], 0)
        self.assertIsNone(classes["hors_sujet"]["recall"])
        # ironie/toxique : proba ≥ 0,5 → positive ; gold aligné → F1 = 1
        self.assertEqual(metrics["ironie_f1"], 1.0)
        self.assertEqual(metrics["toxique_f1"], 1.0)
        # distribution : « all » MAE 25,00 par article, max moyen 50,00
        distribution = metrics["distribution"]
        self.assertEqual(distribution["all"]["mean_mae"], 25.0)
        self.assertEqual(distribution["all"]["mean_max_abs"], 50.0)
        # « on_topic » : proportions renormalisées sur les 3 positions d'avis
        # → MAE 100/3 pour chaque article ici, moyenne 100/3
        self.assertAlmostEqual(distribution["on_topic"]["mean_mae"], 100 / 3, delta=1e-4)
        self.assertAlmostEqual(
            distribution["on_topic"]["per_article"]["lefaso:5"]["mae"], 100 / 3, delta=1e-4
        )
        self.assertAlmostEqual(
            distribution["on_topic"]["per_article"]["lefaso:6"]["mae"], 100 / 3, delta=1e-4
        )
        # IC macro-F1 : [4/9, 1/2], figé par graine (valeur vérifiée à la main)
        bas, haut = metrics["macro_f1_ci"]
        self.assertAlmostEqual(bas, 4 / 9, delta=1e-4)
        self.assertEqual(haut, 0.5)

    def test_le_split_test_seulement_espion(self):
        # l'espion ne voit que les commentaires du test, jamais le train
        espion = Espion()
        evaluate(espion, self.test)
        self.assertEqual(set(espion.vus), TEST_IDS)
        self.assertFalse(TRAIN_IDS & set(espion.vus))
        self.assertEqual(len(espion.vus), 4)

    def test_par_lots_dans_l_ordre_du_test(self):
        espion = Espion()
        evaluate(espion, self.test, chunk=2)
        self.assertEqual(espion.tailles, [2, 2])
        self.assertEqual(
            espion.vus, ["lefaso:5:c1", "lefaso:5:c2", "lefaso:6:c1", "lefaso:6:c2"]
        )

    def test_ironie_et_toxique_non_predites_toutes_none(self):
        metrics = evaluate(SansDrapeau(), self.test)
        self.assertIsNone(metrics["ironie_f1"])  # F1 = null : non calculable
        self.assertIsNone(metrics["toxique_f1"])

    def test_seuil_0_5_inclus(self):
        # proba d'ironie exactement 0,5 → positive (décision figée du docstring)
        metrics = evaluate(DemiThreshold(), self.test)
        # 4 prédictions positives, une seule vraie (c4) → p 1/4, r 1, F1 2/5
        self.assertAlmostEqual(metrics["ironie_f1"], 2 / 5, delta=1e-4)
        # toxique reste None : F1 null
        self.assertIsNone(metrics["toxique_f1"])

    def test_drapeaux_aux_bornes_proba_0_et_1(self):
        # bornes exactes des probabilités (prédicteur ad hoc ProbaBornee)
        # 0,0 → jamais prédit ; le gold comporte ironie (c4) et toxique (c3)
        # → vp = 0, faux_neg = 1 → F1 = 0 exactement (figé, pas de valeur
        # inventée : le cas « rien de positif des deux côtés » donne null,
        # couvert par test_ironie_et_toxique_non_predites_toutes_none)
        metrics = evaluate(ProbaBornee(0.0), self.test)
        self.assertEqual(metrics["ironie_f1"], 0.0)
        self.assertEqual(metrics["toxique_f1"], 0.0)
        # 1,0 → tout prédit positif : 1 vrai sur 4 → p 1/4, r 1, F1 2/5
        metrics = evaluate(ProbaBornee(1.0), self.test)
        self.assertAlmostEqual(metrics["ironie_f1"], 2 / 5, delta=1e-4)
        self.assertAlmostEqual(metrics["toxique_f1"], 2 / 5, delta=1e-4)

    def test_distribution_pcc_calculee_a_la_main(self):
        """PCC (T12) sur la fixture : probabilités de ``FakePredictor``.

        Article 5 : masses fav 0,8 ; def 0,8 ; neu 0,2 ; hs 0,2 (0,7/0,1 par
        commentaire) → (0,4 / 0,4 / 0,1 / 0,1) contre (0,5 / 0 / 0,5 / 0) →
        écarts 10, 40, 40, 10 → MAE 25, max 40 (CC sur les mêmes articles :
        MAE 25, max 50).
        Article 6 : masses 0,2 / 0,8 / 0,2 / 0,8 → (0,1 / 0,4 / 0,1 / 0,4)
        contre (0 / 0,5 / 0 / 0,5) → écarts 40, 10, 10, 40 → MAE 25, max 40.
        »all« : moyenne MAE 25, max moyen 40.
        »on_topic« : article 5 → 800/27, article 6 → 200/9, moyenne 700/27.
        """
        metrics = evaluate(FakePredictor(), self.test)
        pcc = metrics["distribution_pcc"]
        self.assertEqual(list(pcc), ["all", "on_topic"])
        self.assertEqual(
            list(pcc["all"]), ["mean_mae", "mean_max_abs", "mean_mae_ci", "per_article"]
        )
        self.assertEqual(list(pcc["on_topic"]), ["mean_mae", "mean_max_abs", "per_article"])
        self.assertAlmostEqual(pcc["all"]["mean_mae"], 25.0, delta=1e-4)
        self.assertAlmostEqual(pcc["all"]["mean_max_abs"], 40.0, delta=1e-4)
        for post_id in ("lefaso:5", "lefaso:6"):
            article = pcc["all"]["per_article"][post_id]
            self.assertAlmostEqual(article["mae"], 25.0, delta=1e-4)
            self.assertAlmostEqual(article["max_abs"], 40.0, delta=1e-4)
            self.assertEqual(article["n"], 2)
        # la CC est conservée, inchangée, avec son écart max plus grand
        self.assertAlmostEqual(
            metrics["distribution"]["all"]["mean_max_abs"], 50.0, delta=1e-4
        )
        self.assertAlmostEqual(
            pcc["on_topic"]["mean_mae"], 700 / 27, delta=1e-4
        )

    def test_mean_mae_ci_reproductible_a_meme_graine(self):
        """Deux articles aux MAE PCC distinctes (20 et 50) → moyenne 35.

        Prédictions : ``art:a:c1`` → (0,6 / 0,4 / 0 / 0) pour une vérité
        « favorable » (écarts 40 et 40 → MAE 20) ; ``art:b:c1`` → 100 %
        favorable pour une vérité « neutre » (écarts 100 et 100 → MAE 50).
        Le bootstrap par article ne peut donc produire que 20, 35 ou 50.
        """
        exemples = [
            exemple_simple(0, post_id="art:a", comment_id="art:a:c1"),
            exemple_simple(2, post_id="art:b", comment_id="art:b:c1"),
        ]
        predictor = ProbaParCommentaire({
            "art:a:c1": {"favorable": 0.6, "defavorable": 0.4, "neutre": 0.0,
                         "hors_sujet": 0.0},
            "art:b:c1": {"favorable": 1.0, "defavorable": 0.0, "neutre": 0.0,
                         "hors_sujet": 0.0},
        })
        premier = evaluate(predictor, exemples, bootstrap_n=200, seed=2026)
        second = evaluate(predictor, exemples, bootstrap_n=200, seed=2026)
        self.assertAlmostEqual(premier["distribution_pcc"]["all"]["mean_mae"], 35.0,
                               delta=1e-4)
        intervalle = premier["distribution_pcc"]["all"]["mean_mae_ci"]
        self.assertEqual(intervalle, second["distribution_pcc"]["all"]["mean_mae_ci"])
        self.assertLessEqual(intervalle[0], intervalle[1])
        for borne in intervalle:
            self.assertTrue(
                any(abs(borne - possible) < 1e-6 for possible in (20.0, 35.0, 50.0)),
                borne,
            )

    def test_mean_mae_ci_bootstrap_par_article_pas_par_commentaire(self):
        """Renfort R4 : 4 articles de tailles **1, 3, 1, 3** → IC du tirage d'ARTICLES.

        MAE PCC par article (calculées à la main, référence = 100 % favorable
        pour les quatre) :

        - ``art:a`` (1 commentaire) : (0,6 / 0,4 / 0 / 0) → écarts 40 + 40 → 20 ;
        - ``art:b`` (3 commentaires) : (1/0/0), (0/1/0), (0/0/1) → masses
          (1/3 / 1/3 / 1/3) → écarts 200/3 → MAE 100/3 ≈ 33,3333 ;
        - ``art:c`` (1 commentaire) : (0,5 / 0 / 0,5 / 0) → écarts 50 + 50 → 25 ;
        - ``art:d`` (3 commentaires) : (0/1/0), (0/0/1), (0/0/0/1) → masses
          (0 / 1/3 / 1/3 / 1/3) → écarts 100 + 100/3·3 → MAE 50.

        ``mean_mae`` = (20 + 100/3 + 25 + 50) / 4 = 385/12 = 32,0833 : moyenne
        **non pondérée** par la taille des articles. Une moyenne pondérée par
        les commentaires vaudrait
        (20×1 + 100/3×3 + 25×1 + 50×3) / 8 = (20 + 100 + 25 + 150) / 8 = 295/8
        = **36,875** (chiffre vérifié ; il ne s'agit pas de la valeur produite
        par ``evaluate``). L'intervalle est recalculé ici à la main
        (:func:`_ic_articles_attendu`, mêmes articles triés, même graine,
        même nombre de tirages) : il vaut [21,25 ; 43,75] pour 400 tirages.
        Un bootstrap **par commentaire** rééchantillonnerait 8 unités et
        donnerait d'autres bornes (23,75 ; 45,9375) → ce test échouerait.
        """
        exemples = [
            exemple_simple(0, post_id="art:a", comment_id="art:a:c1"),
            exemple_simple(0, post_id="art:b", comment_id="art:b:c1"),
            exemple_simple(0, post_id="art:b", comment_id="art:b:c2"),
            exemple_simple(0, post_id="art:b", comment_id="art:b:c3"),
            exemple_simple(0, post_id="art:c", comment_id="art:c:c1"),
            exemple_simple(0, post_id="art:d", comment_id="art:d:c1"),
            exemple_simple(0, post_id="art:d", comment_id="art:d:c2"),
            exemple_simple(0, post_id="art:d", comment_id="art:d:c3"),
        ]
        probas = {
            "art:a:c1": {"favorable": 0.6, "defavorable": 0.4, "neutre": 0.0,
                         "hors_sujet": 0.0},
            "art:b:c1": {"favorable": 1.0, "defavorable": 0.0, "neutre": 0.0,
                         "hors_sujet": 0.0},
            "art:b:c2": {"favorable": 0.0, "defavorable": 1.0, "neutre": 0.0,
                         "hors_sujet": 0.0},
            "art:b:c3": {"favorable": 0.0, "defavorable": 0.0, "neutre": 1.0,
                         "hors_sujet": 0.0},
            "art:c:c1": {"favorable": 0.5, "defavorable": 0.0, "neutre": 0.5,
                         "hors_sujet": 0.0},
            "art:d:c1": {"favorable": 0.0, "defavorable": 1.0, "neutre": 0.0,
                         "hors_sujet": 0.0},
            "art:d:c2": {"favorable": 0.0, "defavorable": 0.0, "neutre": 1.0,
                         "hors_sujet": 0.0},
            "art:d:c3": {"favorable": 0.0, "defavorable": 0.0, "neutre": 0.0,
                         "hors_sujet": 1.0},
        }
        n_tirages = 400
        metrics = evaluate(
            ProbaParCommentaire(probas), exemples, bootstrap_n=n_tirages, seed=2026
        )
        pcc = metrics["distribution_pcc"]["all"]
        # préalable : les articles n'ont pas la même taille et leurs MAE
        # diffèrent (sinon un tirage de commentaires serait indiscernable)
        self.assertEqual(
            [pcc["per_article"][post_id]["n"] for post_id in ("art:a", "art:b",
                                                              "art:c", "art:d")],
            [1, 3, 1, 3],
        )
        attendus = {"art:a": 20.0, "art:b": 100 / 3, "art:c": 25.0, "art:d": 50.0}
        for post_id, mae in attendus.items():
            self.assertAlmostEqual(pcc["per_article"][post_id]["mae"], mae, delta=1e-4)
        # moyenne non pondérée par le nombre de commentaires
        self.assertAlmostEqual(pcc["mean_mae"], sum(attendus.values()) / 4, delta=1e-4)
        self.assertAlmostEqual(pcc["mean_mae"], 32.0833, delta=1e-4)
        # l'IC est exactement celui du rééchantillonnage des 4 ARTICLES
        intervalle = pcc["mean_mae_ci"]
        attendu = _ic_articles_attendu(attendus, n_tirages, 2026)
        self.assertAlmostEqual(intervalle[0], attendu[0], delta=1e-4)
        self.assertAlmostEqual(intervalle[1], attendu[1], delta=1e-4)
        # valeurs figées (graine 2026, 400 tirages) : ce sont bien les bornes
        # du tirage d'articles, pas celles d'un tirage de commentaires
        self.assertEqual(intervalle, [21.25, 43.75])

    def test_cles_exactes_du_contrat_metrics_json(self):
        """Contrat README §6 : ``distribution_pcc`` suit ``distribution`` (T12).

        Vérifie la constante **et** les clés d'un ``metrics`` réellement produit
        par :func:`evaluate` (une constante juste ne suffirait pas : c'est
        ``evaluate`` qui décide l'ordre écrit).
        """
        self.assertEqual(
            CHAMPS_METRICS,
            (
                "run_id", "version", "n_comments", "n_articles", "accuracy",
                "macro_f1", "macro_f1_ci", "per_class", "confusion", "ironie_f1",
                "toxique_f1", "distribution", "distribution_pcc", "created_at",
            ),
        )
        metrics = evaluate(FakePredictor(), self.test, bootstrap_n=20)
        self.assertEqual(tuple(metrics), CHAMPS_METRICS)
        self.assertLess(
            list(metrics).index("distribution"), list(metrics).index("distribution_pcc")
        )

    def test_aucun_exemple_refuse(self):
        with self.assertRaises(ValueError):
            evaluate(FakePredictor(), [])


class WriteOutputsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        annotation_dir = write_eval_dataset(Path(cls._tmp.name))
        from fasopulse_training.data import load_examples

        cls.test = load_examples(annotation_dir)["test"]
        cls.metrics = evaluate(FakePredictor(), cls.test)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_ecrit_le_contrat_sans_aucun_texte_de_commentaire(self):
        sortie = Path(self._tmp.name) / "eval_out"
        chemin_json, chemin_report = write_outputs(self.metrics, sortie)
        self.assertEqual(chemin_json.name, "metrics.json")
        self.assertEqual(chemin_report.name, "report.md")
        brut_json = chemin_json.read_text(encoding="utf-8")
        report = chemin_report.read_text(encoding="utf-8")
        self.assertEqual(list(json.loads(brut_json)), list(CHAMPS_METRICS))
        # aucun texte de commentaire, aucun identifiant de commentaire
        for texte in TEXTES:
            self.assertNotIn(texte, report)
            self.assertNotIn(texte, brut_json)
        for comment_id in TEST_IDS | TRAIN_IDS:
            self.assertNotIn(comment_id, report)
            self.assertNotIn(comment_id, brut_json)
        # les chiffres attendus sont là, en tableaux
        self.assertIn("| accuracy | 0.5000 |", report)
        self.assertIn("| favorable | 1.0000 | 0.5000 | 0.6667 | 2 |", report)
        self.assertIn("4 commentaires", report)
        self.assertIn("25.0000", report)  # mean_mae « all »

    def test_rapport_pcc_avant_cc_et_libelles(self):
        """Rapport (T12) : PCC est la ligne principale, CC en dessous (comparaison).

        La présence de « IC 95 % » est asserée **sur la ligne PCC**, pas
        n'importe où : la ligne ``macro_f1_ci`` du tableau des métriques porte
        déjà ce libellé (renfort R2). Ici les deux articles ont une MAE PCC de
        25,00 : tous les tirages d'articles valent 25, donc l'intervalle est
        ``[25.0000, 25.0000]`` — valeur attendue écrite en clair.
        """
        report = build_report(self.metrics)
        pcc = "Erreur sur les % par article — PCC (moyenne des probabilités), toutes positions"
        cc = "Erreur sur les % par article — comptage (comparaison), toutes positions"
        self.assertIn(pcc, report)
        self.assertIn(cc, report)
        self.assertIn("comptage (comparaison)", report)
        # PCC d'abord (méthode officielle), CC après (comparaison)
        self.assertLess(report.index(pcc), report.index(cc))
        # la **ligne PCC** porte l'intervalle de confiance (bootstrap par article)
        ligne_pcc = next(
            ligne for ligne in report.splitlines() if ligne.startswith(pcc)
        )
        self.assertIn("[IC 95 % 25.0000, 25.0000]", ligne_pcc)
        self.assertIn("mean_mae = 25.0000 [IC 95 %", ligne_pcc)
        # la ligne CC, elle, ne porte pas d'intervalle (comparaison brute)
        ligne_cc = next(
            ligne for ligne in report.splitlines() if ligne.startswith(cc)
        )
        self.assertNotIn("IC 95 %", ligne_cc)
        # CC garde ses chiffres (écart max moyen 50 contre 40 en PCC)
        self.assertIn("mean_max_abs = 50.0000", report.split(cc)[1])

    def test_cles_du_contrat_fausses_refusees(self):
        with self.assertRaises(ValueError):
            write_outputs({"run_id": "x"}, Path(self._tmp.name))


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.annotation_dir = write_eval_dataset(self.root)
        self.addCleanup(self._tmp.cleanup)

    def _charger(self):
        from fasopulse_training.data import load_examples

        return load_examples(self.annotation_dir)

    def test_run_baseline_majority_sans_torch(self):
        # sous-processus où torch/transformers sont bloqués : la baseline doit marcher
        sortie = self.root / "sortie_majorite"
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['transformers'] = None\n"
            "from fasopulse_evaluation.cli import main\n"
            f"resultat = main(['run', '--baseline', 'majority', '--annotation-dir',"
            f" {str(self.annotation_dir)!r}, '--out', {str(sortie)!r}])\n"
            "print(resultat)\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().splitlines()[-1], "0")
        contenu = json.loads((sortie / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(list(contenu), list(CHAMPS_METRICS))
        self.assertEqual(contenu["run_id"], "majority")
        self.assertTrue((sortie / "report.md").is_file())
        # baseline réglée sur le train (majorité favorable) ; le gold du test
        # n'apparaît nulle part dans la prédiction
        self.assertEqual(contenu["n_comments"], 4)
        # valeurs cohérentes, calculées à la main : train = 1 commentaire
        # « favorable » → « favorable » partout → accuracy 2/4 ;
        # F1 par classe : fav 2/3, def 0, neu 0 → macro-F1 2/9 ; confusion
        # (lignes = vérité) : fav 2 vp, neu et def vers fav, hs vide ;
        # la baseline ne prédit aucun drapeau → ironie/toxique null
        self.assertEqual(contenu["version"], "v1")
        self.assertEqual(contenu["n_articles"], 2)
        self.assertEqual(contenu["accuracy"], 0.5)
        self.assertAlmostEqual(contenu["macro_f1"], 2 / 9, delta=1e-4)
        self.assertEqual(
            contenu["confusion"],
            [[2, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]],
        )
        self.assertIsNone(contenu["ironie_f1"])
        self.assertIsNone(contenu["toxique_f1"])

    def test_run_baseline_random_sans_torch(self):
        pas_torch = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['transformers'] = None\n"
            "from fasopulse_evaluation.cli import main\n"
            f"resultat = main(['run', '--baseline', 'random', '--annotation-dir',"
            f" {str(self.annotation_dir)!r}, '--out',"
            f" {str(self.root / 'sortie_hasard')!r}])\n"
            "print(resultat)\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
        result = subprocess.run(
            [sys.executable, "-c", pas_torch], capture_output=True, text=True, env=env
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().splitlines()[-1], "0")

    def test_run_baseline_prior(self):
        """T12 : ``--baseline prior`` accepté ; PCC d'article = proportions du train."""
        from fasopulse_evaluation.cli import main

        sortie = self.root / "sortie_prior"
        code = main([
            "run", "--baseline", "prior", "--annotation-dir", str(self.annotation_dir),
            "--out", str(sortie),
        ])
        self.assertEqual(code, 0)
        contenu = json.loads((sortie / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(list(contenu), list(CHAMPS_METRICS))
        self.assertEqual(contenu["run_id"], "prior")
        self.assertEqual(contenu["version"], "v1")
        # train de la fixture : 1 seul commentaire « favorable » → proportions
        # (1 / 0 / 0 / 0), identiques pour chaque article (2 articles, 2 comm.)
        # PCC : chaque article prédit 100 % favorable ; article 5 (fav, neu) et
        # article 6 (def, fav) → 50 + 50 = 100/4 → MAE 25, max 50 par article
        # (train à un seul label : ``prior`` y coïncide avec CC ; la distinction
        # « proportions vs classe majoritaire » est vérifiée par
        # test_run_baseline_prior_train_a_deux_labels et tests/test_baselines.py)
        self.assertAlmostEqual(
            contenu["distribution_pcc"]["all"]["mean_mae"], 25.0, delta=1e-4
        )
        self.assertAlmostEqual(
            contenu["distribution_pcc"]["all"]["mean_max_abs"], 50.0, delta=1e-4
        )
        # CC (comparaison) : mêmes prédictions, mêmes valeurs ici
        self.assertAlmostEqual(contenu["distribution"]["all"]["mean_mae"], 25.0,
                               delta=1e-4)

    def test_run_baseline_prior_train_a_deux_labels(self):
        """Renfort R1 : les probabilités ``prior`` ne sont pas one-hot, en PCC aussi.

        Le train de la fixture T4 n'a qu'un label (``prior`` y coïncide avec
        ``majority`` : une implémentation « one-hot majoritaire » passerait).
        Ici le train fictif vaut 3 favorables + 1 neutre → (75 / 0 / 25 / 0),
        identique pour chaque commentaire ; le test est un article dont la
        vérité est (favorable, neutre) :

        - PCC : prédit (75 / 0 / 25 / 0) contre (50 / 0 / 50 / 0) → écarts
          25 + 25 → MAE 12,5, écart max 25 ;
        - CC (comparaison) : la position la plus probable du train partout,
          100 % favorable → écarts 50 + 50 → MAE 25, écart max 50.

        Une implémentation one-hot de ``PriorPredictor`` rendrait PCC = CC
        (25 / 50) et ferait échouer les assertions ci-dessous.
        """
        from fasopulse_evaluation.cli import main

        annotation_dir = write_eval_dataset_train_deux_labels(self.root / "train_deux_labels")
        sortie = self.root / "sortie_prior_deux_labels"
        code = main([
            "run", "--baseline", "prior", "--annotation-dir", str(annotation_dir),
            "--out", str(sortie),
        ])
        self.assertEqual(code, 0)
        contenu = json.loads((sortie / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(list(contenu), list(CHAMPS_METRICS))
        self.assertEqual(contenu["run_id"], "prior")
        self.assertEqual(contenu["n_comments"], 2)
        self.assertEqual(contenu["n_articles"], 1)
        pcc = contenu["distribution_pcc"]["all"]
        self.assertAlmostEqual(pcc["mean_mae"], 12.5, delta=1e-4)
        self.assertAlmostEqual(pcc["mean_max_abs"], 25.0, delta=1e-4)
        # un seul article test : chaque tirage vaut 12,5 → intervalle dégénéré
        self.assertEqual(pcc["mean_mae_ci"], [12.5, 12.5])
        self.assertAlmostEqual(
            contenu["distribution_pcc"]["on_topic"]["mean_mae"], 50 / 3, delta=1e-4
        )
        # CC (comparaison) : prédiction one-hot « favorable » → 25 / 50
        self.assertAlmostEqual(
            contenu["distribution"]["all"]["mean_mae"], 25.0, delta=1e-4
        )
        self.assertAlmostEqual(
            contenu["distribution"]["all"]["mean_max_abs"], 50.0, delta=1e-4
        )
        # preuve directe que PCC ≠ CC : le PCC propage bien les probabilités
        self.assertLess(pcc["mean_mae"], contenu["distribution"]["all"]["mean_mae"])
        self.assertLess(pcc["mean_max_abs"], contenu["distribution"]["all"]["mean_max_abs"])

    def test_baseline_prior_instanciee_par_la_cli(self):
        from fasopulse_evaluation.baselines import PriorPredictor
        from fasopulse_evaluation.cli import BASELINES, _baseline

        self.assertIn("prior", BASELINES)
        self.assertIsInstance(_baseline("prior"), PriorPredictor)

    def test_model_inexistant_code_2(self):
        from fasopulse_evaluation.cli import main

        code = main([
            "run", "--model", str(self.root / "impossible"), "--out", str(self.root / "o")
        ])
        self.assertEqual(code, 2)

    def test_version_incoherente_avec_le_modele_code_2(self):
        # un run.json squelettique v1 : --version v2 doit être refusé explicitement
        modele = self.root / "modele_v1"
        modele.mkdir()
        (modele / "run.json").write_text(
            json.dumps({
                "run_id": "m", "version": "v1",
                "labels": list(LABELS_PLEINS),
                "context_separator": " | ", "max_length": 64,
            }, ensure_ascii=False)
        )
        from fasopulse_evaluation.cli import main

        code = main([
            "run", "--model", str(modele), "--version", "v2", "--out", str(self.root / "o")
        ])
        self.assertEqual(code, 2)

    def test_agreement_en_processus(self):
        from fasopulse_evaluation.cli import main

        dir_accord = write_accord(self.root / "accord")
        sortie = io.StringIO()
        with contextlib.redirect_stdout(sortie):
            code = main(["agreement", "--annotation-dir", str(dir_accord)])
        self.assertEqual(code, 0)
        resultat = json.loads(sortie.getvalue())
        self.assertEqual(resultat["n_comments"], 5)
        self.assertEqual(resultat["unreadable_lines"], 0)
        self.assertEqual(len(resultat["pairs"]), 3)

    def test_agreement_ecrit_dans_un_fichier(self):
        from fasopulse_evaluation.cli import main

        dir_accord = write_accord(self.root / "accord2")
        cible = self.root / "accord.json"
        code = main(["agreement", "--annotation-dir", str(dir_accord), "--out", str(cible)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(cible.read_text(encoding="utf-8"))["n_annotators"], 3)

    def test_compare_tableau_markdown(self):
        from fasopulse_evaluation.cli import main

        data = self._charger()
        maj = self.root / "maj"
        write_outputs(evaluate(FakePredictor(), data["test"]), maj)
        hasard = self.root / "hasard"
        write_outputs(evaluate(RandomPredictor().fit(data["train"]), data["test"]), hasard)
        sortie = io.StringIO()
        with contextlib.redirect_stdout(sortie), self._cwd(self.root):
            code = main(["compare", "*/metrics.json"])
        self.assertEqual(code, 0)
        tableau = sortie.getvalue()
        self.assertIn("| run_id | version |", tableau)
        self.assertIn("fake", tableau)
        self.assertIn("random", tableau)
        self.assertIn("| 0.5000 |", tableau)
        # T14 : la colonne PCC officielle est dans l'en-tête du tableau
        self.assertIn("| pcc_mae_all |", tableau)

    def test_compare_fichier_manquant_code_2(self):
        from fasopulse_evaluation.cli import main

        code = main(["compare", str(self.root / "inconnu" / "metrics.json")])
        self.assertEqual(code, 2)

    # --- T14 : ``compare`` lit la PCC d'abord, puis la CC ------------------

    @staticmethod
    def _metrics_invente(run_id: str, pcc: dict | None, cc: dict | None) -> dict:
        """``metrics.json`` inventé, chiffres ronds choisis pour le test.

        ``pcc=None`` reproduit un fichier **antérieur à T12** (aucune clé
        ``distribution_pcc``) ; ``cc=None`` un fichier sans bloc CC.
        """
        contenu = {
            "run_id": run_id,
            "version": "v1",
            "n_comments": 8,
            "n_articles": 2,
            "accuracy": 0.5,
            "macro_f1": 0.4,
            "macro_f1_ci": [0.25, 0.5],
            "ironie_f1": None,
            "toxique_f1": None,
        }
        if cc is not None:
            contenu["distribution"] = cc
        if pcc is not None:
            contenu["distribution_pcc"] = pcc
        return contenu

    def _ecrire_metrics(self, noms_et_contenus) -> list[Path]:
        chemins: list[Path] = []
        for nom, contenu in noms_et_contenus:
            chemin = self.root / f"{nom}.json"
            chemin.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")
            chemins.append(chemin)
        return chemins

    @staticmethod
    def _cellules(ligne: str) -> list[str]:
        return [cellule.strip() for cellule in ligne.strip().strip("|").split("|")]

    def test_compare_pcc_avant_cc_et_ancien_fichier_en_tirets(self):
        """En-tête exact (PCC puis CC) ; ancien fichier → trois « — » PCC."""
        from fasopulse_evaluation.cli import COLONNES, main

        attendu = (
            "run_id", "version", "n_comments", "n_articles", "accuracy", "macro_f1",
            "macro_f1_ci", "pcc_mae_all", "pcc_mae_all_ci", "pcc_mae_on_topic",
            "cc_mae_all", "cc_mae_on_topic", "ironie_f1", "toxique_f1",
        )
        self.assertEqual(tuple(COLONNES), attendu)
        recent, ancien = self._ecrire_metrics((
            ("recent", self._metrics_invente(
                "recent",
                pcc={
                    "all": {"mean_mae": 12.5, "mean_max_abs": 25.0,
                            "mean_mae_ci": [10.0, 15.0], "per_article": {}},
                    "on_topic": {"mean_mae": 20.0, "mean_max_abs": 30.0,
                                 "per_article": {}},
                },
                cc={
                    "all": {"mean_mae": 33.0, "mean_max_abs": 40.0, "per_article": {}},
                    "on_topic": {"mean_mae": 44.0, "mean_max_abs": 50.0,
                                 "per_article": {}},
                },
            )),
            ("ancien", self._metrics_invente(
                "ancien",
                pcc=None,  # metrics.json d'avant T12 : pas de bloc PCC
                cc={
                    "all": {"mean_mae": 55.0, "mean_max_abs": 60.0, "per_article": {}},
                    "on_topic": {"mean_mae": 66.0, "mean_max_abs": 70.0,
                                 "per_article": {}},
                },
            )),
        ))
        sortie = io.StringIO()
        with contextlib.redirect_stdout(sortie):
            code = main(["compare", str(recent), str(ancien)])
        self.assertEqual(code, 0)
        lignes = sortie.getvalue().strip().splitlines()
        self.assertEqual(len(lignes), 4, "en-tête + séparateur + 2 lignes de données")
        self.assertEqual(
            lignes[0],
            "| run_id | version | n_comments | n_articles | accuracy | macro_f1"
            " | macro_f1_ci | pcc_mae_all | pcc_mae_all_ci | pcc_mae_on_topic"
            " | cc_mae_all | cc_mae_on_topic | ironie_f1 | toxique_f1 |",
        )
        self.assertEqual(lignes[1], "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        recent_cellules = self._cellules(lignes[2])
        # PCC lue dans distribution_pcc, CC dans distribution : valeurs distinctes
        self.assertEqual(recent_cellules[7], "12.5000")
        self.assertEqual(recent_cellules[8], "[10.0000, 15.0000]")
        self.assertEqual(recent_cellules[9], "20.0000")
        self.assertEqual(recent_cellules[10], "33.0000")
        self.assertEqual(recent_cellules[11], "44.0000")
        ancien_cellules = self._cellules(lignes[3])
        self.assertEqual(ancien_cellules[7:10], ["—", "—", "—"])
        self.assertEqual(ancien_cellules[10], "55.0000")
        self.assertEqual(ancien_cellules[11], "66.0000")

    def test_compare_pcc_sous_bloc_manquant_en_tirets(self):
        """``distribution_pcc`` présent mais incomplet → seules les cases absentes en « — »."""
        from fasopulse_evaluation.cli import main

        chemin = self._ecrire_metrics([(
            "partiel",
            self._metrics_invente(
                "partiel",
                pcc={"all": {"mean_mae": 7.0}},  # ni mean_mae_ci ni on_topic
                cc={"all": {"mean_mae": 9.0}, "on_topic": {"mean_mae": 11.0}},
            ),
        )])[0]
        sortie = io.StringIO()
        with contextlib.redirect_stdout(sortie):
            code = main(["compare", str(chemin)])
        self.assertEqual(code, 0)
        cellules = self._cellules(sortie.getvalue().strip().splitlines()[2])
        self.assertEqual(cellules[7:12], ["7.0000", "—", "—", "9.0000", "11.0000"])

    def test_compare_out_ecrit_le_fichier(self):
        """``--out`` écrit le même tableau (en-tête PCC compris) dans un fichier."""
        from fasopulse_evaluation.cli import main

        recent, ancien = self._ecrire_metrics((
            ("recent", self._metrics_invente(
                "recent", pcc={"all": {"mean_mae": 12.5}}, cc={"all": {"mean_mae": 33.0}},
            )),
            ("ancien", self._metrics_invente(
                "ancien", pcc=None, cc={"all": {"mean_mae": 55.0}},
            )),
        ))
        cible = self.root / "comparaison.md"
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["compare", str(recent), str(ancien), "--out", str(cible)])
        self.assertEqual(code, 0)
        texte = cible.read_text(encoding="utf-8")
        lignes = texte.strip().splitlines()
        self.assertEqual(len(lignes), 4)
        self.assertEqual(lignes[0].split(" | ")[7], "pcc_mae_all")
        self.assertEqual(self._cellules(lignes[3])[7:10], ["—", "—", "—"])

    @staticmethod
    @contextlib.contextmanager
    def _cwd(base: Path):
        initial = Path.cwd()
        os.chdir(base)
        try:
            yield
        finally:
            os.chdir(initial)


if __name__ == "__main__":
    unittest.main()


class ZeroShotModelOptionTests(unittest.TestCase):
    """Ajout de Claude (2026-11-04) : chemin local du modèle zero-shot, sans téléchargement."""

    def test_option_passed_to_predictor(self):
        from unittest import mock
        from fasopulse_evaluation import cli

        with mock.patch("fasopulse_evaluation.baselines.ZeroShotSentimentPredictor") as zs:
            cli._baseline("zeroshot", "chemin/local/modele")
            zs.assert_called_once_with("chemin/local/modele")
            zs.reset_mock()
            cli._baseline("zeroshot")
            zs.assert_called_once_with()

    def test_zeroshot_is_not_fitted(self):
        """Correctif 2026-11-05 : le zero-shot n'a pas de ``fit`` (AttributeError sur le PC de l'utilisateur)."""
        import argparse
        from unittest import mock
        from fasopulse_evaluation import cli

        class SansFit:
            run_id, version = "zeroshot-sentiment", "v1"

        args = argparse.Namespace(baseline="zeroshot", zeroshot_model="chemin/local", version=None,
                                  annotation_dir="introuvable", annotator=None, sep=" | ")
        with mock.patch.object(cli, "_baseline", return_value=SansFit()) as fabrique:
            predictor, version = cli._charger_predictor(args)  # ne doit ni appeler fit ni lire le train
        fabrique.assert_called_once_with("zeroshot", "chemin/local")
        self.assertIsInstance(predictor, SansFit)
        self.assertEqual(version, "v1")

