"""Unit tests per NewWasteTracker e draw_waste_tracks."""

from __future__ import annotations

import unittest

import numpy as np

from src.waste_tracker import NewWasteTracker, WasteDetection, draw_waste_tracks


def _make_frame(w: int = 160, h: int = 120, bg_val: int = 40) -> np.ndarray:
    return np.full((h, w, 3), bg_val, dtype=np.uint8)


def _paint_box(frame: np.ndarray, box: tuple[float, float, float, float], val: int = 210) -> np.ndarray:
    out = frame.copy()
    x1, y1, x2, y2 = (int(v) for v in box)
    out[y1:y2, x1:x2] = val
    return out


class TestNewWasteTracker(unittest.TestCase):
    def test_preexisting_background_waste_is_ignored(self) -> None:
        tracker = NewWasteTracker(bg_warmup_sec=1.0, min_persist_frames=3, fg_diff_thr=15.0)
        bg_box = (20.0, 20.0, 50.0, 50.0)
        frame_bg = _paint_box(_make_frame(), bg_box, val=200)

        for t in (0.0, 0.4, 0.8, 1.0):
            res = tracker.update(frame_bg, [WasteDetection(bg_box, 0.9)], t)
            self.assertEqual(res, [])

        # Anche dopo il warmup la stessa discarica pre-esistente resta ignorata
        for t in (1.2, 1.4, 1.6, 1.8, 2.0):
            res = tracker.update(frame_bg, [WasteDetection(bg_box, 0.92)], t)
            self.assertEqual(res, [])
        self.assertEqual(tracker.chunk_new_waste_score(0.0, 3.2), 0.0)

    def test_hallucination_on_unchanged_bg_is_not_confirmed(self) -> None:
        tracker = NewWasteTracker(bg_warmup_sec=1.0, min_persist_frames=3, fg_diff_thr=15.0)
        clean = _make_frame(bg_val=50)
        for t in (0.0, 0.5, 1.0):
            tracker.update(clean, [], t)

        halluc_box = (60.0, 60.0, 85.0, 85.0)
        for t in (1.2, 1.4, 1.6, 1.8, 2.0):
            res = tracker.update(clean, [WasteDetection(halluc_box, 0.85)], t)
            self.assertEqual(res, [])
        self.assertEqual(tracker.chunk_new_waste_score(0.0, 3.2), 0.0)

    def test_moving_object_does_not_confirm_until_stationary(self) -> None:
        tracker = NewWasteTracker(
            bg_warmup_sec=1.0, min_persist_frames=3, max_drift_frac=0.05, fg_diff_thr=15.0
        )
        clean = _make_frame(bg_val=30)
        for t in (0.0, 0.5, 1.0):
            tracker.update(clean, [], t)

        # Spostamento continuo troppo rapido oltre max_drift_frac (diag ~= 200 -> 15px > 10px)
        for i, t in enumerate((1.2, 1.4, 1.6, 1.8)):
            bx = (20.0 + i * 16.0, 40.0, 40.0 + i * 16.0, 60.0)
            frame = _paint_box(clean, bx, val=220)
            res = tracker.update(frame, [WasteDetection(bx, 0.8)], t)
            self.assertEqual(res, [])

    def test_new_stationary_waste_confirms_locks_and_scores_causally(self) -> None:
        tracker = NewWasteTracker(bg_warmup_sec=1.0, min_persist_frames=3, fg_diff_thr=15.0)
        clean = _make_frame(bg_val=35)
        for t in (0.0, 0.5, 1.0):
            tracker.update(clean, [], t)

        bag_box = (80.0, 50.0, 105.0, 75.0)
        bag_frame = _paint_box(clean, bag_box, val=215)

        self.assertEqual(tracker.update(bag_frame, [WasteDetection(bag_box, 0.72)], 3.4), [])
        self.assertEqual(tracker.update(bag_frame, [WasteDetection(bag_box, 0.81)], 3.6), [])
        confirmed = tracker.update(bag_frame, [WasteDetection(bag_box, 0.79)], 3.8)
        self.assertEqual(len(confirmed), 1)
        self.assertTrue(confirmed[0].confirmed)
        self.assertAlmostEqual(confirmed[0].confirmed_t or -1.0, 3.8, places=5)

        # Resta bloccata anche senza detection nei frame successivi
        still_locked = tracker.update(bag_frame, [], 5.0)
        self.assertEqual(len(still_locked), 1)

        # Causalita': chunk [0.0, 3.2] e' prima di confirmed_t=3.8 -> 0.0; [3.2, 6.4] -> 0.81
        self.assertEqual(tracker.chunk_new_waste_score(0.0, 3.2), 0.0)
        self.assertAlmostEqual(tracker.chunk_new_waste_score(3.2, 6.4), 0.81, places=5)

        vis = draw_waste_tracks(bag_frame, still_locked)
        self.assertEqual(vis.shape, bag_frame.shape)
        self.assertEqual(vis.dtype, bag_frame.dtype)


if __name__ == "__main__":
    unittest.main()
