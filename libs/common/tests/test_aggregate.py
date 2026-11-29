import unittest

from fasopulse_common import POSITIONS, EmptyDistributionError, Position, SchemaError, distribution, distribution_error

F, D, N, H = POSITIONS


class DistributionTests(unittest.TestCase):
    def test_counts_include_zeros(self):
        dist = distribution(["favorable", F, D])
        self.assertEqual(dict(dist.counts), {F: 2, D: 1, N: 0, H: 0})
        self.assertEqual(dist.total, 3)

    def test_percentages_sum_to_100(self):
        dist = distribution([F, D, N])
        pct = dist.percentages()
        self.assertEqual(pct, {F: 33.4, D: 33.3, N: 33.3, H: 0.0})
        self.assertAlmostEqual(sum(pct.values()), 100.0)
        self.assertEqual(distribution([F] * 2 + [D] * 5).percentages(decimals=0), {F: 29.0, D: 71.0, N: 0.0, H: 0.0})

    def test_many_random_sums(self):
        import random
        rng = random.Random(0)
        for _ in range(200):
            dist = distribution(rng.choice(POSITIONS) for _ in range(rng.randint(1, 50)))
            for decimals in (0, 1, 2):
                self.assertAlmostEqual(sum(dist.percentages(decimals=decimals).values()), 100.0, places=6)

    def test_among_excludes_off_topic(self):
        dist = distribution([F, F, D, H, H, H])
        self.assertEqual(dist.percentages(among=[D, F]), {F: 66.7, D: 33.3})
        self.assertEqual(dist.proportions(among=["favorable", "defavorable"]), {F: 2 / 3, D: 1 / 3})

    def test_empty(self):
        with self.assertRaises(EmptyDistributionError):
            distribution([]).percentages()
        with self.assertRaises(EmptyDistributionError):
            distribution([H]).percentages(among=[F, D, N])
        self.assertEqual(distribution([]).to_dict(),
                         {"total": 0, "counts": {"favorable": 0, "defavorable": 0, "neutre": 0, "hors_sujet": 0},
                          "percentages": None})

    def test_bad_values(self):
        with self.assertRaises(SchemaError):
            distribution(["positif"])
        with self.assertRaises(ValueError):
            distribution([F]).percentages(among=[])
        with self.assertRaises(ValueError):
            distribution([F]).percentages(among=[F, F])

    def test_to_dict(self):
        self.assertEqual(distribution([F, D]).to_dict(among=[F, D]),
                         {"total": 2, "counts": {"favorable": 1, "defavorable": 1},
                          "percentages": {"favorable": 50.0, "defavorable": 50.0}})


class DistributionErrorTests(unittest.TestCase):
    def test_error(self):
        pred = distribution([F] * 6 + [D] * 4)    # 60 / 40 / 0 / 0
        ref = distribution([F] * 5 + [D] * 3 + [N] * 2)  # 50 / 30 / 20 / 0
        err = distribution_error(pred, ref)
        self.assertAlmostEqual(err.per_label[F], 10.0)
        self.assertAlmostEqual(err.per_label[N], 20.0)
        self.assertAlmostEqual(err.mae, 10.0)
        self.assertAlmostEqual(err.max_abs, 20.0)

    def test_identical(self):
        dist = distribution([F, D, N, H])
        self.assertEqual(distribution_error(dist, dist).max_abs, 0.0)


if __name__ == "__main__":
    unittest.main()
