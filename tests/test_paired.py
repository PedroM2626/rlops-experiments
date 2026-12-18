import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ppo-empirical-studies" / "02_factorial_attribution"))
from analyze_stats import bootstrap_paired_ci, holm, sign_flip_p


class PairedTests(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(bootstrap_paired_ci([0]*5, 100, np.random.default_rng(0)), (0, 0, 0, 1))
        self.assertEqual(sign_flip_p([0, 1, 0]), 1)
        self.assertEqual(sign_flip_p([1, -1]), 1)

    def test_exact(self):
        self.assertEqual(sign_flip_p([1]*5), 2/32)
        self.assertEqual(sign_flip_p([-1, -2, 0]), 0.5)
        np.testing.assert_allclose(holm([.04, .01, .03]), [.06, .03, .06])
        for invalid in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                sign_flip_p(invalid)
