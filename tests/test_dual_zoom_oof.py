"""Unit tests per eval_oof_dual_zoom.py (Both-Zoom, Logit Blend, Nested OOF Temp Scaling)."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from eval_oof_dual_zoom import (
    _prob_to_logit,
    _sigmoid,
    apply_fold_temperatures,
    blend_chunks_pair,
    fit_temperature_oof,
)


class TestDualZoomOOF(unittest.TestCase):
    def test_prob_logit_roundtrip(self) -> None:
        for p in (0.01, 0.25, 0.5, 0.75, 0.99):
            self.assertAlmostEqual(_sigmoid(_prob_to_logit(p)), p, places=6)
        self.assertTrue(math.isfinite(_prob_to_logit(0.0)))
        self.assertTrue(math.isfinite(_prob_to_logit(1.0)))
        self.assertLess(_prob_to_logit(0.0), -10.0)
        self.assertGreater(_prob_to_logit(1.0), 10.0)

    def test_blend_chunks_prob_vs_logit(self) -> None:
        ch_a = {"v1": [(0.0, 3.2, 0.02)]}
        ch_b = {"v1": [(0.0, 3.2, 0.95)]}

        p_prob = blend_chunks_pair(ch_a, ch_b, 0.5, 0.5, mode="prob")["v1"][0][2]
        p_logit = blend_chunks_pair(ch_a, ch_b, 0.5, 0.5, mode="logit")["v1"][0][2]
        self.assertAlmostEqual(p_prob, 0.485, places=3)
        self.assertLess(p_logit, 0.40)

        # Temperature > 1 sposta la confidenza verso 0.5
        ch_hi = {"v1": [(0.0, 3.2, 0.90)]}
        p_uncal = blend_chunks_pair(ch_hi, ch_hi, 1.0, 0.0, mode="prob", temp_a=1.0)["v1"][0][2]
        p_cal = blend_chunks_pair(ch_hi, ch_hi, 1.0, 0.0, mode="prob", temp_a=2.0)["v1"][0][2]
        self.assertGreater(p_uncal, p_cal)
        self.assertGreater(p_cal, 0.5)

    def test_fit_temperature_oof_recovers_overconfidence(self) -> None:
        chunks = {}
        gt = {}
        fold_of = {}
        # 20 video sintetici (10 pos, 10 neg) su 5 fold con logit sovra-amplificati (*2.5)
        for i in range(20):
            stem = f"vid{i:04d}"
            fold_of[stem] = i % 5
            is_pos = i < 10
            if is_pos:
                gt[stem] = {"label": "true", "timestamp": 4.0}
                # Chunk pre-evento negativo (rumoroso), chunk azione positivo (molto estremo)
                chunks[stem] = [
                    (0.0, 3.2, _sigmoid(-1.2 * 2.5 if i % 4 != 0 else 0.9 * 2.5)),
                    (3.2, 6.4, _sigmoid(1.5 * 2.5 if i % 5 != 0 else -0.8 * 2.5)),
                ]
            else:
                gt[stem] = {"label": "false", "timestamp": -1}
                chunks[stem] = [
                    (0.0, 3.2, _sigmoid(-1.4 * 2.5 if i % 4 != 0 else 1.0 * 2.5)),
                    (3.2, 6.4, _sigmoid(-1.1 * 2.5)),
                ]

        t_map, t_mean, t_std = fit_temperature_oof(chunks, gt, fold_of, folds=5)
        self.assertEqual(len(t_map), 5)
        self.assertGreater(t_mean, 1.5)
        self.assertGreaterEqual(t_std, 0.0)

        cal = apply_fold_temperatures(chunks, fold_of, t_map)

        def _all_bce(ch: dict) -> float:
            ls, ts = [], []
            for s, rows in ch.items():
                is_pos = gt[s]["label"] == "true"
                for idx, (_, _, p) in enumerate(rows):
                    ls.append(_prob_to_logit(p))
                    ts.append(1.0 if (is_pos and idx == 1) else 0.0)
            return float(
                F.binary_cross_entropy_with_logits(
                    torch.tensor(ls, dtype=torch.float32),
                    torch.tensor(ts, dtype=torch.float32),
                ).item()
            )

        self.assertLess(_all_bce(cal), _all_bce(chunks))


if __name__ == "__main__":
    unittest.main()
