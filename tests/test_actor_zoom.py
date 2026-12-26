"""Unit tests per Esperimento #3 (`eval_actor_zoom_oof.py`): Actor-Anchored Zoom."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from eval_actor_zoom_oof import combine_actor_zoom_prob, select_actor_crop_box
from src.tta_zoom import compute_motion_crop_box


class TestActorZoom(unittest.TestCase):
    def test_person_priority_and_stationary_car_loses(self) -> None:
        h, w = 120, 200
        frames = []
        for i in range(6):
            fr = np.full((h, w, 3), 100, dtype=np.uint8)
            # Persona che si muove a sinistra (x ~ 20..45)
            dx = 2 * i
            cv2.rectangle(fr, (18 + dx, 40), (42 + dx, 95), (240, 240, 240), -1)
            # Auto parcheggiata completamente ferma a destra (x ~ 130..185)
            cv2.rectangle(fr, (130, 50), (185, 95), (30, 30, 30), -1)
            frames.append(fr)

        dets = [
            (0, 0.70, (18, 40, 52, 95)),   # person (attiva)
            (2, 0.95, (130, 50, 185, 95)), # car (parcheggiata, ferma)
        ]
        box, has_actor, actor_motion = select_actor_crop_box(frames, dets, zoom_frac=0.55)
        self.assertTrue(has_actor)
        self.assertGreater(actor_motion, 0.5)
        x1, y1, x2, y2 = box
        cx = 0.5 * (x1 + x2)
        self.assertLess(cx, w * 0.5)  # centrato sulla persona a sinistra!
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, w)
        self.assertLessEqual(y2, h)
        self.assertEqual(x2 - x1, int(round(w * 0.55)))
        self.assertEqual(y2 - y1, int(round(h * 0.55)))

    def test_empty_detections_fallback_to_motion_zoom(self) -> None:
        h, w = 100, 160
        frames = [np.full((h, w, 3), 80, dtype=np.uint8) for _ in range(4)]
        box_a, has_actor, m_a = select_actor_crop_box(frames, [], zoom_frac=0.55, min_motion=5.0)
        box_m, m_m = compute_motion_crop_box(frames, zoom_frac=0.55, min_motion=5.0)
        self.assertFalse(has_actor)
        self.assertEqual(box_a, box_m)
        self.assertAlmostEqual(m_a, m_m, places=6)

    def test_combine_actor_zoom_prob_modes(self) -> None:
        pf, pfl, pmz, paz = 0.4, 0.6, 0.8, 0.9  # p_tta = 0.5
        self.assertAlmostEqual(
            combine_actor_zoom_prob(pf, pfl, pmz, 10.0, paz, True, 3.0, mode="full", zoom_weight=0.25),
            0.4,
            places=6,
        )
        self.assertAlmostEqual(
            combine_actor_zoom_prob(pf, pfl, pmz, 10.0, paz, True, 3.0, mode="motion", zoom_weight=0.25),
            0.75 * 0.5 + 0.25 * 0.8,
            places=6,
        )
        self.assertAlmostEqual(
            combine_actor_zoom_prob(pf, pfl, pmz, 10.0, paz, True, 3.0, mode="actor", zoom_weight=0.25),
            0.75 * 0.5 + 0.25 * 0.9,
            places=6,
        )
        # Actor assente -> fallback a motion zoom se m_peak >= zoom_gate
        self.assertAlmostEqual(
            combine_actor_zoom_prob(pf, pfl, pmz, 10.0, paz, False, 0.0, mode="actor", zoom_weight=0.25),
            0.75 * 0.5 + 0.25 * 0.8,
            places=6,
        )
        # Hybrid usa media dei due zoom quando entrambi attivi
        self.assertAlmostEqual(
            combine_actor_zoom_prob(pf, pfl, pmz, 10.0, paz, True, 3.0, mode="hybrid", zoom_weight=0.25),
            0.75 * 0.5 + 0.25 * 0.85,
            places=6,
        )
        # actor_only non fa fallback a motion zoom quando nessun attore
        self.assertAlmostEqual(
            combine_actor_zoom_prob(pf, pfl, pmz, 10.0, paz, False, 0.0, mode="actor_only", zoom_weight=0.25),
            0.5,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
