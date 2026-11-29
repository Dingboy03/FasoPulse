"""Agrégation PCC (moyenne des probabilités) — données inventées."""
import unittest

from fasopulse_common import (
    POSITIONS, EmptyDistributionError, SoftDistribution, distribution,
    distribution_error, soft_distribution,
)

F, D, N, H = POSITIONS
ON = POSITIONS[:3]


def ligne(f, d, n, h):
    return {F.value: f, D.value: d, N.value: n, H.value: h}


class SoftDistributionTests(unittest.TestCase):
    def test_un_chaud_egal_au_comptage(self):
        rows = [ligne(1, 0, 0, 0), ligne(0, 1, 0, 0), ligne(0, 1, 0, 0), ligne(0, 0, 0, 1)]
        dure = distribution([F, D, D, H])
        for among in (POSITIONS, ON):
            with self.subTest(among=len(among)):
                self.assertEqual(soft_distribution(rows).percentages(among), dure.percentages(among))

    def test_moyenne_des_probabilites(self):
        dist = soft_distribution([ligne(.6, .2, .2, 0), ligne(.2, .2, .6, 0)])
        self.assertEqual(dist.total, 2)
        self.assertAlmostEqual(dist.proportions()[N], 0.4)

    def test_somme_exactement_100(self):
        dist = soft_distribution([ligne(1/3, 1/3, 1/3, 0)] * 7 + [ligne(.1, .2, .3, .4)])
        for among in (POSITIONS, ON):
            for dec in (0, 1, 2):
                with self.subTest(among=len(among), dec=dec):
                    self.assertAlmostEqual(sum(dist.percentages(among, dec).values()), 100.0, places=9)

    def test_sur_le_sujet_renormalise(self):
        dist = soft_distribution([ligne(.25, .25, 0, .5)])
        self.assertEqual(dist.percentages(ON), {F: 50.0, D: 50.0, N: 0.0})

    def test_vide_et_masse_nulle(self):
        with self.assertRaises(EmptyDistributionError):
            soft_distribution([]).proportions()
        with self.assertRaises(EmptyDistributionError):
            soft_distribution([ligne(0, 0, 0, 1)]).proportions(ON)

    def test_entrees_invalides(self):
        for row in ({F.value: 1.0}, ligne(.5, .5, .5, 0), ligne(1.2, -.2, 0, 0)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                soft_distribution([row])

    def test_erreur_de_distribution_mixte(self):
        pred = soft_distribution([ligne(.5, .5, 0, 0)])
        ref = distribution([F, D])
        self.assertEqual(distribution_error(pred, ref).mae, 0.0)
        self.assertIsInstance(pred, SoftDistribution)


if __name__ == "__main__":
    unittest.main()
