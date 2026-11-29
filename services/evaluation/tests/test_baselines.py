"""Tests de :mod:`fasopulse_evaluation.baselines` — réglées sur le train uniquement.

Le train fictif ``TRAIN`` vaut : 2 favorables, 1 neutre, 1 hors_sujet.
Les effectifs attendus ci-dessous en sont dérivés à la main. Le test
« aucune fuite » donne à ``fit`` un train réduit (labels 1, 1) et vérifie
que les prédictions restent défavorables : les baselines ne connaissent
jamais le split test.

Référence ``prior`` (T12) : proportions du train identiques pour chaque
commentaire ; en PCC, la distribution d'un article est donc exactement
(0,5 / 0 / 0,25 / 0,25), quelle que soit sa taille.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from fasopulse_common import ModelInput

from fasopulse_evaluation.baselines import (
    DEFAULT_MODEL, MajorityPredictor, PriorPredictor, RandomPredictor,
    SENTIMENT_TO_POSITION, ZeroShotSentimentPredictor, probs_from_scores,
    sentiment_to_position,
)
from fasopulse_evaluation.metrics import article_errors_pcc

FAV, DEF, NEU, HS = "favorable", "defavorable", "neutre", "hors_sujet"


def entree(comment_id: str = "e:c1") -> ModelInput:
    return ModelInput(comment_id, "v1", ("Titre fictif.",), "Cible fictive.")


TRAIN = [
    SimpleNamespace(label=0),  # favorable
    SimpleNamespace(label=0),  # favorable
    SimpleNamespace(label=2),  # neutre
    SimpleNamespace(label=3),  # hors_sujet
]


class MajorityTest(unittest.TestCase):
    def test_majorite_du_train_et_probas(self):
        predictor = MajorityPredictor().fit(TRAIN)
        self.assertEqual(predictor.version, "v1")
        self.assertEqual(predictor.run_id, "majority")
        sorties = predictor.predict([entree(), entree("e:c2")])
        self.assertEqual(len(sorties), 2)
        self.assertEqual(sorties[0].position, "favorable")
        self.assertEqual(
            sorties[0].probs,
            {"favorable": 1.0, "defavorable": 0.0, "neutre": 0.0, "hors_sujet": 0.0},
        )

    def test_egalite_de_compte_le_canon_gagne(self):
        # 1 favorable / 1 hors_sujet : départage dans l'ordre canonique (choix figé)
        predictor = MajorityPredictor().fit(
            [SimpleNamespace(label=0), SimpleNamespace(label=3)]
        )
        self.assertEqual(predictor.predict([entree()])[0].position, "favorable")

    def test_fit_est_chainable(self):
        predictor = MajorityPredictor()
        self.assertIs(predictor.fit(TRAIN), predictor)

    def test_fit_sans_exemple_refuse(self):
        with self.assertRaises(ValueError):
            MajorityPredictor().fit([])

    def test_predict_avant_fit_refuse(self):
        with self.assertRaises(ValueError):
            MajorityPredictor().predict([entree()])

    def test_aucune_fuite_du_test(self):
        # le train est (défavorable, défavorable) ; le « gold du test » fictif
        # serait favorable×2 : s'il fuyait, la prédiction changerait
        predictor = MajorityPredictor().fit(
            [SimpleNamespace(label=1), SimpleNamespace(label=1)]
        )
        self.assertEqual(predictor.predict([entree()])[0].position, "defavorable")


class RandomTest(unittest.TestCase):
    def test_probas_proportions_du_train(self):
        predictor = RandomPredictor().fit(TRAIN)
        sorties = predictor.predict([entree()])
        attendus = {"favorable": 2 / 4, "defavorable": 0.0, "neutre": 1 / 4, "hors_sujet": 1 / 4}
        for label, valeur in attendus.items():
            self.assertAlmostEqual(sorties[0].probs[label], valeur, places=12)

    def test_reproductible_a_meme_graine(self):
        predictor = RandomPredictor(seed=2026).fit(TRAIN)
        premier = [s.position for s in predictor.predict([entree(f"r:c{i}") for i in range(30)])]
        second = [s.position for s in predictor.predict([entree(f"r:c{i}") for i in range(30)])]
        self.assertEqual(premier, second)

    def test_graines_differentes_tirent_differemment(self):
        # deux graines différentes sur 200 tirages : les suites obtenues
        # diffèrent (comportement déterministe vérifié une fois pour parties)
        un = RandomPredictor(seed=1).fit(TRAIN).predict([entree(f"u:c{i}") for i in range(200)])
        deux = RandomPredictor(seed=2).fit(TRAIN).predict([entree(f"d:c{i}") for i in range(200)])
        self.assertEqual(len(un), 200)
        self.assertNotEqual([s.position for s in un], [s.position for s in deux])

    def test_probas_ne_regardent_pas_le_test(self):
        # train fictif de 3 favorables : probs = 1.0 pour favorable, quelle
        # que soit la prédiction tirée ; le split test n'intervient nulle part
        predictor = RandomPredictor().fit([SimpleNamespace(label=0)] * 3)
        for sortie in predictor.predict([entree()]):
            self.assertEqual(sortie.probs["favorable"], 1.0)

    def test_predict_avant_fit_refuse(self):
        with self.assertRaises(ValueError):
            RandomPredictor().predict([entree()])


class PriorTest(unittest.TestCase):
    """Référence ``prior`` : proportions des labels du train, identiques partout."""

    def test_probas_proportions_du_train(self):
        # TRAIN : 2 favorables / 1 neutre / 1 hors_sujet sur 4
        predictor = PriorPredictor().fit(TRAIN)
        self.assertEqual(predictor.run_id, "prior")
        self.assertEqual(predictor.version, "v1")
        sorties = predictor.predict([entree("p:c1"), entree("p:c2"), entree("p:c3")])
        attendus = {"favorable": 0.5, "defavorable": 0.0, "neutre": 0.25, "hors_sujet": 0.25}
        for sortie in sorties:
            for label, valeur in attendus.items():
                self.assertAlmostEqual(sortie.probs[label], valeur, places=12)
            # position = la plus probable de la distribution du train
            self.assertEqual(sortie.position, "favorable")

    def test_egalite_de_compte_le_canon_gagne(self):
        # 1 favorable / 1 hors_sujet : départage dans l'ordre canonique (figé)
        predictor = PriorPredictor().fit(
            [SimpleNamespace(label=0), SimpleNamespace(label=3)]
        )
        sortie = predictor.predict([entree()])[0]
        self.assertEqual(sortie.position, "favorable")
        self.assertAlmostEqual(sortie.probs["favorable"], 0.5, places=12)
        self.assertAlmostEqual(sortie.probs["hors_sujet"], 0.5, places=12)

    def test_fit_est_chainable(self):
        predictor = PriorPredictor()
        self.assertIs(predictor.fit(TRAIN), predictor)

    def test_fit_sans_exemple_refuse(self):
        with self.assertRaises(ValueError):
            PriorPredictor().fit([])

    def test_predict_avant_fit_message_clair(self):
        with self.assertRaises(ValueError) as contexte:
            PriorPredictor().predict([entree()])
        self.assertIn(
            "ajuster la baseline d'abord (fit sur le train)", str(contexte.exception)
        )

    def test_pcc_d_un_article_egale_les_proportions_du_train(self):
        """En PCC, deux articles inventés donnent exactement les proportions du train.

        Article ``art:a`` : 2 commentaires, vérité (fav, neu) ;
        article ``art:b`` : 2 commentaires, vérité (def, hs).
        Chaque prédiction vaut (0,5 / 0 / 0,25 / 0,25) → masses d'article
        (1 / 0 / 0,5 / 0,5) → proportions (0,5 / 0 / 0,25 / 0,25), quel que
        soit le nombre de commentaires.
        »all« : art:a → écarts neu 25 et hs 25 → MAE 12,5, max 25 ;
        art:b → écarts fav 50, def 50, neu 25, hs 25 → MAE 37,5, max 50 ;
        moyennes 25,0 et 37,5.
        """
        predictor = PriorPredictor().fit(TRAIN)
        predictions = predictor.predict(
            [entree(f"art:a:c{i}") for i in range(2)]
            + [entree(f"art:b:c{i}") for i in range(2)]
        )
        probas = [p.probs for p in predictions]
        by_article = {
            "art:a": (probas[:2], [FAV, NEU]),
            "art:b": (probas[2:], [DEF, HS]),
        }
        resultat = article_errors_pcc(by_article)
        self.assertAlmostEqual(resultat["all"]["per_article"]["art:a"]["mae"], 12.5,
                               places=12)
        self.assertAlmostEqual(resultat["all"]["per_article"]["art:a"]["max_abs"], 25.0,
                               places=12)
        self.assertAlmostEqual(resultat["all"]["per_article"]["art:b"]["mae"], 37.5,
                               places=12)
        self.assertAlmostEqual(resultat["all"]["per_article"]["art:b"]["max_abs"], 50.0,
                               places=12)
        self.assertAlmostEqual(resultat["all"]["mean_mae"], 25.0, places=12)
        self.assertAlmostEqual(resultat["all"]["mean_max_abs"], 37.5, places=12)


class ZeroShotHelpersTest(unittest.TestCase):
    def test_correspondance_du_cahier_des_charges(self):
        self.assertEqual(SENTIMENT_TO_POSITION["positive"], "favorable")
        self.assertEqual(SENTIMENT_TO_POSITION["negative"], "defavorable")
        self.assertEqual(SENTIMENT_TO_POSITION["neutral"], "neutre")
        self.assertEqual(sentiment_to_position("positive"), "favorable")
        self.assertEqual(sentiment_to_position("NEGATIVE"), "defavorable")

    def test_hors_sujet_jamais_predit(self):
        probas = probs_from_scores({"positive": 0.4, "negative": 0.4, "neutral": 0.2})
        self.assertEqual(probas["favorable"], 0.4)
        self.assertEqual(probas["defavorable"], 0.4)
        self.assertEqual(probas["neutre"], 0.2)
        self.assertEqual(probas["hors_sujet"], 0.0)
        self.assertAlmostEqual(sum(probas.values()), 1.0, places=12)

    def test_etiquette_inconnue_rejoint_neutre(self):
        probas = probs_from_scores({"anger": 0.6, "neutral": 0.4})
        self.assertEqual(probas["neutre"], 1.0)
        self.assertEqual(probas["hors_sujet"], 0.0)

    def test_scores_vides_refuses(self):
        with self.assertRaises(ValueError):
            probs_from_scores({})

    def test_modele_par_defaut(self):
        self.assertEqual(DEFAULT_MODEL, "cardiffnlp/twitter-xlm-roberta-base-sentiment")

    def test_constructeur_sans_torch_importerror(self):
        """Le constructeur exige l'extra [model] : ImportError sans torch/transformers."""
        import sys

        sauve = {"torch": sys.modules.get("torch"), "transformers": sys.modules.get("transformers")}
        sys.modules["torch"] = None          # « import torch » échouera
        sys.modules["transformers"] = None
        try:
            with self.assertRaises(ImportError):
                ZeroShotSentimentPredictor()
        finally:
            for cle, valeur in sauve.items():
                if valeur is None:
                    sys.modules.pop(cle, None)
                else:
                    sys.modules[cle] = valeur


if __name__ == "__main__":
    unittest.main()
