"""Tests de :mod:`fasopulse_evaluation.metrics` — cas calculés à la main.

Références de calcul :

- cas 8 commentaires : gold = (fav, fav, def, neu, neu, neu, hs, fav),
  pred = (fav, neu, def, neu, fav, neu, hs, fav)
  → confusion vérifiée, exactitude 6/8 = 0,75, macro-F1 = 5/6 ;
- distribution : article a prédit (fav, fav, def) pour (fav, def, def)
  → écart 100/3 sur fav et def, 0 ailleurs → MAE = 50/3 ≈ 16,67 points ;
  article b prédit (hs, hs) pour (fav, neut) → écart fav 50, neut 50, hs 100
  → MAE = 50 points (toutes positions) ; MAE indéfinie “on_topic” (None) ;
- PCC (T12) : deux articles aux probabilités inventées, calcul intégral
  écrit dans ``ArticleErrorsPccTest`` (CC et PCC diffèrent sur les deux).
"""
from __future__ import annotations

import unittest

from fasopulse_common import POSITIONS

from fasopulse_evaluation.metrics import (
    LABELS, accuracy, article_errors, article_errors_pcc, binary_f1, bootstrap_ci,
    confusion, macro_f1, per_class,
)

FAV, DEF, NEU, HS = LABELS

GOLD8 = [FAV, FAV, DEF, NEU, NEU, NEU, HS, FAV]
PRED8 = [FAV, NEU, DEF, NEU, FAV, NEU, HS, FAV]
CONFUSION8 = [
    # lignes = vérité ; colonnes favourable, defavorable, neutre, hors_sujet
    [2, 0, 1, 0],
    [0, 1, 0, 0],
    [1, 0, 2, 0],
    [0, 0, 0, 1],
]


class ConfusionTest(unittest.TestCase):
    def test_matrice_4x4_calculee_a_la_main(self):
        self.assertEqual(confusion(GOLD8, PRED8), CONFUSION8)

    def test_lignes_veulent_dire_verite(self):
        # la ligne hors_sujet compte uniquement ses 2 vrais hors_sujet :
        # le premier tombe sur hors_sujet, le second sur defavorable ;
        # le vrai favorable prédit hors_sujet tombe sur la ligne favorable
        matrice = confusion([HS, HS, FAV], [HS, DEF, HS])
        self.assertEqual(matrice[3], [0, 1, 0, 1])
        self.assertEqual(matrice[0], [0, 0, 0, 1])

    def test_label_inconnu_refuse(self):
        with self.assertRaises(ValueError):
            confusion(["favorable"], ["inconnue"], LABELS)

    def test_longueurs_et_vide(self):
        with self.assertRaises(ValueError):
            confusion(GOLD8, PRED8[:-1])
        with self.assertRaises(ValueError):
            confusion([], [])


class PerClassTest(unittest.TestCase):
    def test_precision_recall_f1_support_a_la_main(self):
        classes = per_class(GOLD8, PRED8)
        self.assertEqual(classes["favorable"]["support"], 3)
        self.assertAlmostEqual(classes["favorable"]["precision"], 2 / 3, places=12)
        self.assertAlmostEqual(classes["favorable"]["recall"], 2 / 3, places=12)
        self.assertAlmostEqual(classes["favorable"]["f1"], 2 / 3, places=12)
        for classe in ("defavorable", "hors_sujet"):
            self.assertEqual(classes[classe]["precision"], 1.0)
            self.assertEqual(classes[classe]["recall"], 1.0)
            self.assertEqual(classes[classe]["f1"], 1.0)
        self.assertEqual(classes["neutre"]["support"], 3)
        self.assertAlmostEqual(classes["neutre"]["f1"], 2 / 3, places=12)

    def test_classe_absente_du_gold_et_jamais_predite_tout_none(self):
        # non calculable → None partout (règle AGENTS n° 9), jamais 0 inventé
        classes = per_class([FAV], [FAV])
        self.assertEqual(
            classes["hors_sujet"],
            {"precision": None, "recall": None, "f1": None, "support": 0},
        )

    def test_classe_absente_du_gold_mais_predite_f1_zero(self):
        # aucun vrai positif possible → F1 0.0 ; rappel non calculable → None
        classes = per_class([FAV], [HS])
        self.assertEqual(classes["hors_sujet"]["precision"], 0.0)
        self.assertIsNone(classes["hors_sujet"]["recall"])
        self.assertEqual(classes["hors_sujet"]["f1"], 0.0)


class MacroF1Test(unittest.TestCase):
    def test_moyenne_sur_les_classes_presentes_dans_gold(self):
        # F1 : fav 2/3, def 1, neu 2/3, hs 1 → moyenne (10/3)/4 = 5/6
        self.assertAlmostEqual(macro_f1(GOLD8, PRED8), 5 / 6, places=12)

    def test_classe_presente_mais_jamais_predite_compte_a_zero(self):
        # fav F1 2/3 (p 1, r 1/2), neutre F1 0 (présent, jamais prédit) → 1/3
        self.assertAlmostEqual(macro_f1([FAV, NEU], [FAV, FAV]), 1 / 3, places=12)

    def test_classe_absente_ne_compte_pas(self):
        # gold = (fav, fav), pred = (fav, neut) : seules les classes présentes
        # dans gold comptent (fav : p 1, r 1/2 → F1 2/3) → macro 2/3
        self.assertAlmostEqual(macro_f1([FAV, FAV], [FAV, NEU]), 2 / 3, places=12)


class AccuracyTest(unittest.TestCase):
    def test_exactitude_6_sur_8(self):
        self.assertAlmostEqual(accuracy(GOLD8, PRED8), 0.75, places=12)


class BinaryF1Test(unittest.TestCase):
    def test_f1_binaire_1_sur_3(self):
        # vp = 1 (c1), faux_pos = 2 (c3, c4), faux_neg = 2 (c2, c5)
        # → p = 1/3, r = 1/3, F1 = 1/3
        self.assertAlmostEqual(
            binary_f1([True, True, False, False, True],
                      [True, False, True, True, False]),
            1 / 3, places=12,
        )

    def test_f1_parfait(self):
        self.assertEqual(binary_f1([True, False], [True, False]), 1.0)

    def test_aucun_positif_de_part_et_autre_none(self):
        # non calculable : None (on refuse d'inventer 0)
        self.assertIsNone(binary_f1([False, False], [False, False]))

    def test_positifs_predits_pour_rien_f1_zero(self):
        self.assertEqual(binary_f1([False, False], [True, True]), 0.0)

    def test_bornes_proba_0_et_1(self):
        # proba 0,0 : jamais prédit → F1 = 0 dès qu'il existe un positif gold
        self.assertEqual(binary_f1([True, False], [False, False]), 0.0)
        # proba 1,0 : tout prédit positif → F1 = 1 quand le gold est tout positif
        self.assertEqual(binary_f1([True, True], [True, True]), 1.0)


class ArticleErrorsTest(unittest.TestCase):
    BY_ARTICLE = {
        "post_a": ([FAV, FAV, DEF], [FAV, DEF, DEF]),
        "post_b": ([HS, HS], [FAV, NEU]),
    }

    def test_structure_fige_par_le_cahier_des_charges(self):
        resultat = article_errors(self.BY_ARTICLE)
        self.assertEqual(list(resultat), ["all", "on_topic"])
        for bloc in ("all", "on_topic"):
            self.assertEqual(
                list(resultat[bloc]), ["mean_mae", "mean_max_abs", "per_article"]
            )
            self.assertEqual(
                list(resultat[bloc]["per_article"]["post_a"]), ["mae", "max_abs", "n"]
            )

    def test_mae_article_a_calculee_a_la_main(self):
        # article a : écart fav 100/3·, def 100/3·, neutre 0, hs 0 →
        # MAE = (100/3 + 100/3)/4 = 50/3, max 100/3
        resultat = article_errors(self.BY_ARTICLE)
        article = resultat["all"]["per_article"]["post_a"]
        self.assertAlmostEqual(article["mae"], 50 / 3, places=12)
        self.assertAlmostEqual(article["max_abs"], 100 / 3, places=12)
        self.assertEqual(article["n"], 3)

    def test_article_b_toutes_positions(self):
        # article b : prédit 100 % hors_sujet contre (fav 50 %, neut 50 %)
        # écart : fav 50, def 0, neut 50, hs 100 → MAE 200/4 = 50, max 100
        resultat = article_errors(self.BY_ARTICLE)
        article = resultat["all"]["per_article"]["post_b"]
        self.assertAlmostEqual(article["mae"], 50.0, places=12)
        self.assertAlmostEqual(article["max_abs"], 100.0, places=12)

    def test_on_topic_article_thematiquement_vide_none(self):
        # « on_topic » (défaut : sans hors_sujet) : l'article b est prédit
        # 100 % hors_sujet — les pourcentages sur les 3 positions d'avis y
        # sont indéfinis → None, et l'article est exclu des moyennes (jamais 0)
        resultat = article_errors(self.BY_ARTICLE)
        article = resultat["on_topic"]["per_article"]["post_b"]
        self.assertIsNone(article["mae"])
        self.assertIsNone(article["max_abs"])
        self.assertEqual(article["n"], 2)
        # moyenne on_topic : article a seul : sur 3 positions, MAE 100/3 → 200/9
        self.assertAlmostEqual(resultat["on_topic"]["mean_mae"], 200 / 9, places=12)

    def test_moyennes_bloque_all(self):
        resultat = article_errors(self.BY_ARTICLE)
        self.assertAlmostEqual(resultat["all"]["mean_mae"], (50 / 3 + 50) / 2, places=12)
        self.assertAlmostEqual(
            resultat["all"]["mean_max_abs"], (100 / 3 + 100) / 2, places=12
        )

    def test_among_positions_explicites_egale_all(self):
        # among=POSITIONS : le bloc « on_topic » égale la portée « all »
        # (décision documentée dans le docstring)
        resultat = article_errors(self.BY_ARTICLE, among=POSITIONS)
        self.assertAlmostEqual(
            resultat["on_topic"]["mean_mae"], resultat["all"]["mean_mae"], places=12
        )


class ArticleErrorsPccTest(unittest.TestCase):
    """Agrégation PCC (T12) : moyenne des probabilités, référence = comptage.

    Deux articles inventés, un commentaire par prédiction :

    - ``post_a`` : prédictions (0,6 / 0,2 / 0,1 / 0,1) et (0,1 / 0,5 / 0,3 / 0,1)
      → CC : (fav, def) ; masses PCC : fav 0,7 ; def 0,7 ; neu 0,4 ; hs 0,2.
      Référence (fav, neu). **all** : PCC (0,35 / 0,35 / 0,2 / 0,1) contre
      (0,5 / 0 / 0,5 / 0) → écarts 15, 35, 30, 10 → MAE = 90/4 = 22,5,
      max 35 ; CC (0,5 / 0,5 / 0 / 0) contre la même référence → écarts 0,
      50, 50, 0 → MAE 25, max 50 (CC ≠ PCC). **on_topic** : masses
      renormalisées 1,8 → 0,3889 / 0,3889 / 0,2222 contre 0,5 / 0 / 0,5 →
      écarts 11,11, 38,89, 27,78 → MAE 700/27, max 38,89.
    - ``post_b`` : prédictions (0,1 / 0,1 / 0,1 / 0,7) et (0 / 0 / 0,5 / 0,5)
      → CC : (hs, hs) ; masses PCC : 0,1 / 0,1 / 0,6 / 1,2. Référence
      (fav, neu). **all** : PCC (0,05 / 0,05 / 0,3 / 0,6) → écarts 45, 5,
      20, 60 → MAE 32,5, max 60 ; CC : 100 % hs → MAE 50, max 100.
      **on_topic** : masses 0,8 → 0,125 / 0,125 / 0,75 → écarts 37,5,
      12,5, 25 → MAE 25, max 37,5 ; CC : aucune prédiction d'avis → None.
    """

    BY_ARTICLE_PCC = {
        "post_a": (
            [
                {"favorable": 0.6, "defavorable": 0.2, "neutre": 0.1, "hors_sujet": 0.1},
                {"favorable": 0.1, "defavorable": 0.5, "neutre": 0.3, "hors_sujet": 0.1},
            ],
            [FAV, NEU],
        ),
        "post_b": (
            [
                {"favorable": 0.1, "defavorable": 0.1, "neutre": 0.1, "hors_sujet": 0.7},
                {"favorable": 0.0, "defavorable": 0.0, "neutre": 0.5, "hors_sujet": 0.5},
            ],
            [FAV, NEU],
        ),
    }

    def test_structure_identique_a_article_errors_sur_les_memes_articles(self):
        """Fige la structure de ``article_errors_pcc`` : clés et imbrication (forme), puis ordre.

        Deux comparaisons complémentaires, sur les mêmes articles :

        1. ``squelette`` : comparaison **réelle** des deux sorties (forme
           récursive : les clés présentes à chaque niveau, les valeurs étant
           remplacées par un marqueur). La comparaison de dictionnaires Python
           étant **insensible à l'ordre**, ce test prouve que chaque niveau
           porte bien les mêmes clés, pas leur ordre ;
        2. les ``assertEqual(list(...))`` qui suivent figent l'**ordre** des
           clés de premier niveau, des blocs et des articles — c'est là que
           l'ordre du contrat (README §6) est vérifié.

        Rien n'est perdu par rapport à la version précédente (qui n'assertait
        que les clés littérales) : les deux aspects sont couverts, et chaque
        assertion dit ce qu'elle fige.
        """
        def squelette(valeur):
            if isinstance(valeur, dict):
                return {cle: squelette(v) for cle, v in valeur.items()}
            return "valeur"

        pcc = article_errors_pcc(self.BY_ARTICLE_PCC)
        cc = article_errors(
            {
                post_id: (
                    [max(LABELS, key=lambda label, p=p: p[label]) for p in probas],
                    gold,
                )
                for post_id, (probas, gold) in self.BY_ARTICLE_PCC.items()
            }
        )
        self.assertEqual(squelette(pcc), squelette(cc))
        # clés littérales : ce que le contrat fige
        self.assertEqual(list(pcc), ["all", "on_topic"])
        for bloc in ("all", "on_topic"):
            self.assertEqual(
                list(pcc[bloc]), ["mean_mae", "mean_max_abs", "per_article"]
            )
            self.assertEqual(
                list(pcc[bloc]["per_article"]["post_a"]), ["mae", "max_abs", "n"]
            )

    def test_article_a_all_calcule_a_la_main(self):
        article = article_errors_pcc(self.BY_ARTICLE_PCC)["all"]["per_article"]["post_a"]
        self.assertAlmostEqual(article["mae"], 22.5, places=12)
        self.assertAlmostEqual(article["max_abs"], 35.0, places=12)
        self.assertEqual(article["n"], 2)

    def test_article_b_all_calcule_a_la_main(self):
        article = article_errors_pcc(self.BY_ARTICLE_PCC)["all"]["per_article"]["post_b"]
        self.assertAlmostEqual(article["mae"], 32.5, places=12)
        self.assertAlmostEqual(article["max_abs"], 60.0, places=12)

    def test_moyennes_all_calculees_a_la_main(self):
        resultat = article_errors_pcc(self.BY_ARTICLE_PCC)
        # (22,5 + 32,5) / 2 = 27,5 ; (35 + 60) / 2 = 47,5
        self.assertAlmostEqual(resultat["all"]["mean_mae"], 27.5, places=12)
        self.assertAlmostEqual(resultat["all"]["mean_max_abs"], 47.5, places=12)

    @staticmethod
    def _positions_les_plus_probables() -> dict[str, tuple[list[str], list[str]]]:
        """Vue **CC** des mêmes articles : argmax des mêmes probabilités.

        Règle de départage = canon ``LABELS`` (comme ``PriorPredictor`` et
        ``MajorityPredictor``) : ``post_b`` a une égalité neutre/hors_sujet
        (0,5 / 0,5) sur son second commentaire, ``neutre`` l'emporte.
        """
        return {
            post_id: (
                [max(LABELS, key=lambda label, p=p: p[label]) for p in probas],
                gold,
            )
            for post_id, (probas, gold) in
            ArticleErrorsPccTest.BY_ARTICLE_PCC.items()
        }

    def test_cc_et_pcc_different_sur_les_memes_articles(self):
        """CC dérivée par argmax des **mêmes** probabilités que la PCC.

        Positions CC (argmax, départage canon) : ``post_a`` → (favorable,
        defavorable), ``post_b`` → (hors_sujet, neutre). Écarts contre
        (favorable, neutre) :

        - ``post_a`` : (50 / 50 / 0 / 0) → 0 + 50 + 50 + 0 → MAE 25, max 50 ;
        - ``post_b`` : (0 / 0 / 50 / 50) → 50 + 0 + 0 + 50 → MAE 25, max 50 ;
        - moyennes CC : MAE 25, max 50 — contre PCC 27,5 et 47,5.

        Les positions ne sont plus écrites à la main : si la PCC était calculée
        comme une CC (argmax), les deux blocs coïncideraient et le test
        tomberait.
        """
        cc = article_errors(self._positions_les_plus_probables())
        pcc = article_errors_pcc(self.BY_ARTICLE_PCC)
        self.assertEqual(
            {post_id: positions for post_id, (positions, _) in
             self._positions_les_plus_probables().items()},
            {"post_a": [FAV, DEF], "post_b": [HS, NEU]},
        )
        self.assertAlmostEqual(cc["all"]["mean_mae"], 25.0, places=12)
        self.assertAlmostEqual(cc["all"]["mean_max_abs"], 50.0, places=12)
        self.assertAlmostEqual(pcc["all"]["mean_mae"], 27.5, places=12)
        self.assertAlmostEqual(pcc["all"]["mean_max_abs"], 47.5, places=12)
        self.assertNotAlmostEqual(
            cc["all"]["mean_mae"], pcc["all"]["mean_mae"], places=6
        )
        self.assertNotAlmostEqual(
            cc["all"]["mean_max_abs"], pcc["all"]["mean_max_abs"], places=6
        )

    def test_article_a_on_topic_calcule_a_la_main(self):
        resultat = article_errors_pcc(self.BY_ARTICLE_PCC)
        article = resultat["on_topic"]["per_article"]["post_a"]
        self.assertAlmostEqual(article["mae"], 700 / 27, places=9)
        self.assertAlmostEqual(article["max_abs"], 100 * 7 / 18, places=9)
        # post_b on_topic : (37,5 + 12,5 + 25) / 3 = 25, max 37,5
        self.assertAlmostEqual(
            resultat["on_topic"]["per_article"]["post_b"]["mae"], 25.0, places=9
        )
        self.assertAlmostEqual(
            resultat["on_topic"]["per_article"]["post_b"]["max_abs"], 37.5, places=9
        )
        # moyenne on_topic = (700/27 + 25) / 2 ; max moyen = (100·7/18 + 37,5) / 2
        self.assertAlmostEqual(
            resultat["on_topic"]["mean_mae"], (700 / 27 + 25) / 2, places=9
        )
        self.assertAlmostEqual(
            resultat["on_topic"]["mean_max_abs"], (100 * 7 / 18 + 37.5) / 2, places=9
        )

    def test_article_sans_masse_dans_la_portee_exclu_des_moyennes(self):
        # « article_hors_sujet » n'a que du hors_sujet prédit : en on_topic, la
        # masse est nulle → mae/max_abs None et article exclu (jamais compté 0)
        by_article = {
            "article_plein": (
                [{"favorable": 0.8, "defavorable": 0.0, "neutre": 0.2, "hors_sujet": 0.0}],
                [FAV],
            ),
            "article_hors_sujet": (
                [{"favorable": 0.0, "defavorable": 0.0, "neutre": 0.0, "hors_sujet": 1.0}],
                [FAV],
            ),
        }
        resultat = article_errors_pcc(by_article)
        vide = resultat["on_topic"]["per_article"]["article_hors_sujet"]
        self.assertIsNone(vide["mae"])
        self.assertIsNone(vide["max_abs"])
        self.assertEqual(vide["n"], 1)
        # « article_plein » seul retenu : (20 + 0 + 20) / 3 = 40/3
        self.assertAlmostEqual(resultat["on_topic"]["mean_mae"], 40 / 3, places=12)
        # toutes positions, les deux articles sont calculables :
        # plein (0,8 / 0 / 0,2) contre 100 % fav → 20 + 0 + 20 + 0 = 40/4 = 10 ;
        # hors_sujet (100 % hs) contre 100 % fav → 100 + 100 = 200/4 = 50
        self.assertAlmostEqual(resultat["all"]["mean_mae"], 30.0, places=12)

    def test_probas_invalides_refusees(self):
        # une probabilité qui ne somme pas à 1 n'est pas une exclusion :
        # l'erreur remonte (bug d'entrée, pas portée vide)
        by_article = {
            "post_a": (
                [{"favorable": 0.5, "defavorable": 0.5, "neutre": 0.5, "hors_sujet": 0.5}],
                [FAV],
            )
        }
        with self.assertRaises(ValueError):
            article_errors_pcc(by_article)


class BootstrapTest(unittest.TestCase):
    def test_un_article_metric_constante_intervalle_degenere(self):
        # un seul article : chaque rééchantillon contient ce seul article,
        # la métrique est constante → l'intervalle est (m, m)
        by_article = {"solo": ([FAV, DEF], [FAV, DEF])}
        self.assertEqual(bootstrap_ci(by_article, lambda s: 0.5), (0.5, 0.5))

    def test_reproductible_a_meme_graine(self):
        by_article = dict(ArticleErrorsTest.BY_ARTICLE)
        premier = bootstrap_ci(by_article, lambda s: 0.0, n=7, seed=2026)
        second = bootstrap_ci(by_article, lambda s: 0.0, n=7, seed=2026)
        self.assertEqual(premier, second)

    def test_valeurs_toujours_moyennes_ponderees(self):
        # avec métrique par article {mae(a) = 50/3, mae(b) = 50}, chaque
        # tirage renvoie une moyenne pondérée de ces deux valeurs,
        # donc une valeur de {50/3, 50, 100/3} — l'IC n'en sort jamais
        by_article = dict(ArticleErrorsTest.BY_ARTICLE)
        bas, haut = bootstrap_ci(by_article, mae_all, n=1, seed=3)
        self.assertTrue(BootstrapPossibles.contient(bas), bas)
        self.assertTrue(BootstrapPossibles.contient(haut), haut)
        self.assertLessEqual(bas, haut)

    def test_rechantillonnage_bornes_dans_le_bon_ensemble(self):
        by_article = dict(ArticleErrorsTest.BY_ARTICLE)
        bas, haut = bootstrap_ci(by_article, mae_all, n=600, seed=2026)
        self.assertTrue(BootstrapPossibles.contient(bas), bas)
        self.assertTrue(BootstrapPossibles.contient(haut), haut)
        self.assertLessEqual(bas, haut)

    def test_valeurs_None_ecartees(self):
        # la métrique renvoie None une fois sur deux : seules les valeurs
        # calculées entrent dans le quantile
        valeurs = [1.0, None]

        def metrique(_tirage: dict):
            return valeurs.pop(0)

        bas, haut = bootstrap_ci({"solo": ([FAV], [FAV])}, metrique, n=2, seed=0)
        self.assertEqual((bas, haut), (1.0, 1.0))

    def test_mauvais_parametres(self):
        with self.assertRaises(ValueError):
            bootstrap_ci({}, lambda s: 1.0)
        with self.assertRaises(ValueError):
            bootstrap_ci({"solo": ([FAV], [FAV])}, lambda s: 1.0, n=0)
        with self.assertRaises(ValueError):
            bootstrap_ci({"solo": ([FAV], [FAV])}, lambda s: 1.0, alpha=0.0)


def mae_all(tirage: dict) -> float:
    """Métrique de bootstrap : MAE « all » du rééchantillon d'articles."""
    return article_errors(tirage)["all"]["mean_mae"]


class BootstrapPossibles:
    """Moyennes pondérées possibles : mae(a) = 50/3, mae(b) = 50,
    moyennes mixtes = (50/3 + 50)/2 = 100/3."""

    POSSIBLES = (50 / 3, 50.0, 100 / 3)

    @staticmethod
    def contient(valeur: float) -> bool:
        return any(abs(valeur - possible) < 1e-9 for possible in BootstrapPossibles.POSSIBLES)


if __name__ == "__main__":
    unittest.main()
