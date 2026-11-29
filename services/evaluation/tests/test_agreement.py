"""Tests de :mod:`fasopulse_evaluation.agreement` — kappa calculés à la main.

Paires des fixtures (``fixtures.accord_dataset``) :

- ``A1`` / ``A2`` : 4 commentaires partagés (c1..c4), accords bruts sur 3/4.
  marges a (A1) : fav 2, neutre 1, def 1 ; marges b (A2) : fav 1, neutre 2, def 1
  → pe = (2·1 + 1·2 + 1·1)/16 = 5/16 ; po = 3/4
  → kappa = (12 − 5)/(16 − 5) = 7/11 ≈ 0,636 364 ;
- ``A1`` / ``A1-bis`` : 3 commentaires partagés, identiques → kappa = 1
  (règle d'auto-accord : même base avant le premier « - ») ;
- ``A1-bis`` / ``A2`` : 3 commentaires partagés, po = 2/3,
  pe = (2·1 + 1·2)/9 = 4/9 → kappa = (6 − 4)/(9 − 4) = 2/5.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fasopulse_evaluation import cohen_kappa, pairwise_agreement
from fasopulse_evaluation.agreement import LABELS

from .fixtures import write_accord

FAV, DEF, NEU, HS = LABELS


class KappaTest(unittest.TestCase):
    def test_kappa_parfait_listes_identiques(self):
        self.assertEqual(cohen_kappa([FAV, DEF, NEU], [FAV, DEF, NEU]), 1.0)

    def test_kappa_zero_au_hasard(self):
        # po = 1/2, pe = 1/2 → kappa = 0 (seulement ce que le hasard explique)
        self.assertAlmostEqual(cohen_kappa([FAV, FAV, DEF, DEF], [FAV, DEF, FAV, DEF]), 0.0, places=12)

    def test_kappa_7sur11_mains(self):
        a = [FAV, FAV, NEU, DEF]
        b = [FAV, NEU, NEU, DEF]
        # po = 3/4 ; pe = (2·1 + 1·2 + 1·1)/16 = 5/16 → (12−5)/11 = 7/11
        self.assertAlmostEqual(cohen_kappa(a, b), 7 / 11, places=12)

    def test_kappa_ou_les_deux_sont_constantes_daccord(self):
        # pe = po = 1 : formule indéfinie → kappa parfait par convention
        self.assertEqual(cohen_kappa([DEF, DEF], [DEF, DEF]), 1.0)

    def test_kappa_negatif_daccord_moins_que_le_hazard(self):
        # a = (fav, def), b = (def, fav) : po = 0, pe = 1/2 → kappa = −1
        self.assertAlmostEqual(cohen_kappa([FAV, DEF], [DEF, FAV]), -1.0, places=12)

    def test_longueurs_differentes_et_vide(self):
        with self.assertRaises(ValueError):
            cohen_kappa([FAV], [FAV, NEU])
        with self.assertRaises(ValueError):
            cohen_kappa([], [])


class PairwiseAgreementTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir_ = Path(self._tmp.name)

    def test_paires_calculees_a_la_main(self):
        resultat = pairwise_agreement(write_accord(self.dir_))
        self.assertEqual(resultat["n_annotations"], 12)
        self.assertEqual(resultat["n_comments"], 5)
        # c1, c2, c3, c4 ont ≥ 2 annotateurs ; c5 n'a qu'A1
        self.assertEqual(resultat["n_comments_multi"], 4)
        self.assertEqual(resultat["n_annotators"], 3)

        paires = {tuple(pair["annotators"]): pair for pair in resultat["pairs"]}
        self.assertEqual(
            sorted(paires), [("A1", "A1-bis"), ("A1", "A2"), ("A1-bis", "A2")]
        )

        a1_a1bis = paires[("A1", "A1-bis")]
        self.assertEqual(a1_a1bis["kind"], "auto")
        self.assertEqual(a1_a1bis["n_comments"], 3)
        self.assertEqual(a1_a1bis["raw_agreement"], 1.0)
        self.assertEqual(a1_a1bis["kappa"], 1.0)
        # lignes = A1, colonnes = A1-bis : les deux annotateurs se répondent
        # favorable/favorable ×2 puis neutre/neutre ×1
        self.assertEqual(a1_a1bis["confusion"][0], [2, 0, 0, 0])
        self.assertEqual(a1_a1bis["confusion"][2], [0, 0, 1, 0])

        a1_a2 = paires[("A1", "A2")]
        self.assertEqual(a1_a2["kind"], "independant")
        self.assertEqual(a1_a2["n_comments"], 4)
        self.assertAlmostEqual(a1_a2["raw_agreement"], 0.75, places=12)
        self.assertAlmostEqual(a1_a2["kappa"], 7 / 11, places=12)
        # ligne A1 favorable : c1 réponse favorable, c2 réponse neutre
        self.assertEqual(a1_a2["confusion"][0], [1, 0, 1, 0])
        # ligne A1 neutre : seul c3, réponse neutre aussi
        self.assertEqual(a1_a2["confusion"][2], [0, 0, 1, 0])

        bis_a2 = paires[("A1-bis", "A2")]
        self.assertEqual(bis_a2["kind"], "independant")
        self.assertAlmostEqual(bis_a2["kappa"], 2 / 5, places=12)
        self.assertAlmostEqual(bis_a2["raw_agreement"], 2 / 3, places=12)

    def test_lignes_tronquees_tolerrees_et_comptees(self):
        # coupure d'écriture : JSON tronqué + JSON valide non schéma
        extra = (
            '{"comment_id": "art:x:c9", "annotator": "A2", "position": "fav'  # JSON tronqué
            "\n"
            '{"comment_id": "art:x:c9"}'  # hors schéma (champs manquants)
            "\n"
            "\n"  # ligne vide : ni lue, ni comptée
        )
        resultat = pairwise_agreement(write_accord(self.dir_, extra_plain=extra))
        self.assertEqual(resultat["unreadable_lines"], 2)
        # les lignes illisibles n'ont pas été prises : mêmes kappas que le cas sain
        paires = {tuple(pair["annotators"]): pair for pair in resultat["pairs"]}
        self.assertAlmostEqual(paires[("A1", "A2")]["kappa"], 7 / 11, places=12)

    def test_une_seule_annotation_pas_de_paire(self):
        un = Path(self._tmp.name) / "un"
        write_accord(un, [{"comment_id": "c", "annotator": "A1", "position": "favorable",
                           "ironie": False, "toxique": False, "annotated_at": None}])
        resultat = pairwise_agreement(un)
        self.assertEqual(resultat["pairs"], [])
        self.assertEqual(resultat["n_comments_multi"], 0)

    def test_fichier_absent(self):
        with self.assertRaises(FileNotFoundError):
            pairwise_agreement(self.dir_ / "autre_dossier")


if __name__ == "__main__":
    unittest.main()
