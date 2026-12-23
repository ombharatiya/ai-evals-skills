"""The arithmetic, against published values and against the starters' own copy of it."""
import math
import random
import unittest

import support  # noqa: F401  puts the tools and the starter on the path
from ai_evals_cli import stats
from evals import gate, metrics


class PublishedValues(unittest.TestCase):
    def close(self, got, want, digits=4):
        self.assertEqual([round(x, digits) for x in got], list(want))

    def test_wilson(self):
        # Newcombe 1998, "Two-sided confidence intervals for the single proportion", table I, method 3.
        z = 1.959964
        self.close(stats.wilson(81, 263, z), (0.2553, 0.3662))
        self.close(stats.wilson(15, 148, z), (0.0624, 0.1605))
        self.close(stats.wilson(0, 20, z), (0.0, 0.1611))
        self.close(stats.wilson(1, 29, z), (0.0061, 0.1718))

    def test_no_rows_means_no_interval(self):
        self.assertTrue(all(math.isnan(x) for x in stats.wilson(0, 0)))

    def test_unpaired_difference(self):
        # Newcombe 1998, "Interval estimation for the difference between independent proportions", method 10.
        d = stats.unpaired_delta(48, 80, 56, 70, 1.959964)
        self.close((d.delta, d.lo, d.hi), (0.2, 0.0524, 0.3339))

    def test_kappa(self):
        # Cohen's textbook table: 20 both yes, 15 both no, 5 and 10 split.
        a = ["yes"] * 25 + ["no"] * 25
        b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
        self.assertAlmostEqual(stats.cohen_kappa(a, b), 0.4)
        self.assertTrue(math.isnan(stats.cohen_kappa(["yes"] * 5, ["yes"] * 5)))

    def test_rows_for_change_uses_the_guide_formula(self):
        self.assertEqual(stats.rows_for_change(0.05, 0.2), 628)
        self.assertAlmostEqual(stats.detectable_change(628, 0.2), 0.05, places=3)


class SameAsTheStarters(unittest.TestCase):
    """A number from `compare` or `check-judge` must match the one from the harness, to the last digit."""

    def test_on_random_tables(self):
        draws = random.Random(7)
        for _ in range(400):
            a, b, c, d = (draws.randrange(0, 60) for _ in range(4))
            if not a + b + c + d:
                continue
            base = {str(i): i < a + b for i in range(a + b + c + d)}
            cand = {str(i): i < a or a + b <= i < a + b + c for i in range(a + b + c + d)}
            theirs, ours = gate.paired_delta(base, cand), stats.paired_delta(a, b, c, d)
            self.assertEqual((ours.delta, ours.lo, ours.hi), (theirs.delta, *theirs.ci))
            self.assertEqual(stats.band(ours), gate.band(theirs))
            self.assertEqual(stats.wilson(a, a + b + c + d), metrics.wilson(a, a + b + c + d))
            theirs_c = metrics.Confusion(tp=a, fn=b, fp=c, tn=d)
            human, judge = [True] * (a + b) + [False] * (c + d), [True] * a + [False] * b + [True] * c + [False] * d
            ours_k, theirs_k = stats.cohen_kappa(human, judge), metrics.cohen_kappa(theirs_c)
            self.assertTrue(math.isnan(ours_k) and math.isnan(theirs_k) or abs(ours_k - theirs_k) < 1e-12, (a, b, c, d))

    def test_rows_a_gate_needs(self):
        for rate, window in ((0.85, 0.01), (0.95, 0.01), (0.7, 0.02)):
            self.assertEqual(stats.rows_for_indifference(rate, window), gate.rows_for_indifference(rate, window))


class Bands(unittest.TestCase):
    def band(self, both, worse, better, neither):
        return stats.band(stats.paired_delta(both, worse, better, neither))

    def test_each_one(self):
        self.assertEqual(self.band(150, 2, 30, 18), "ship")
        self.assertEqual(self.band(160, 10, 12, 18), "hold")
        self.assertEqual(self.band(150, 30, 2, 18), "block")
        self.assertEqual(self.band(9000, 160, 20, 820), "investigate")

    def test_a_tiny_set_never_ships_on_agreement(self):
        self.assertEqual(self.band(10, 0, 0, 0), "hold")


if __name__ == "__main__":
    unittest.main()
