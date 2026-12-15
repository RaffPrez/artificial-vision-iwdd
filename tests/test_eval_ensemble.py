"""Unit tests for multi-model holdout tuning helpers in eval_ensemble.py."""

import unittest

import eval_ensemble as ee


class TestEvalEnsembleHelpers(unittest.TestCase):
    def test_weight_grid_3_models_step_01(self) -> None:
        grid = ee._generate_weight_grid(n_models=3, step=0.1, min_active=2)
        # 66 total compositions of 10 into 3 nonnegative parts minus 3 singletons = 63
        self.assertEqual(len(grid), 63)
        for combo in grid:
            self.assertEqual(len(combo), 3)
            self.assertAlmostEqual(sum(combo), 1.0, places=4)
            self.assertGreaterEqual(sum(1 for w in combo if w > 0), 2)
        self.assertIn((0.4, 0.4, 0.2), grid)
        self.assertNotIn((1.0, 0.0, 0.0), grid)

    def test_blend_chunks_multi_weighted_average(self) -> None:
        c_a = {"v1": [(0.0, 3.2, 0.2), (3.2, 6.4, 0.8)]}
        c_b = {"v1": [(0.0, 3.2, 0.5), (3.2, 6.4, 0.4)]}
        c_c = {"v1": [(0.0, 3.2, 0.8), (3.2, 6.4, 0.2)]}
        blended = ee._blend_chunks_multi([c_a, c_b, c_c], (0.2, 0.5, 0.3))
        self.assertEqual(len(blended["v1"]), 2)
        self.assertAlmostEqual(blended["v1"][0][2], 0.2 * 0.2 + 0.5 * 0.5 + 0.3 * 0.8, places=6)
        self.assertAlmostEqual(blended["v1"][1][2], 0.2 * 0.8 + 0.5 * 0.4 + 0.3 * 0.2, places=6)

    def test_selection_key_prefers_balanced_weights_on_tie(self) -> None:
        m = {"f1": 0.75, "delay_abs_mean": 2.0}
        k_bal = ee._selection_key((0.3, 0.4, 0.3), 0.50, m)
        k_ext = ee._selection_key((0.8, 0.1, 0.1), 0.50, m)
        self.assertGreater(k_bal, k_ext)


if __name__ == "__main__":
    unittest.main()
