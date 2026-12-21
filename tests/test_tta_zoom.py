"""Unit tests per src/tta_zoom.py (Motion-Zoom 2x + Flip-TTA)."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn

from src.tta_zoom import (
    combine_tta_zoom_prob,
    compute_chunk_luma_chroma,
    compute_motion_crop_box,
    predict_chunk_tta_zoom,
)


class TestTTAZoom(unittest.TestCase):
    def test_motion_crop_tracks_small_moving_object(self) -> None:
        h, w = 240, 320
        frames: list[np.ndarray] = []
        for t in range(16):
            fr = np.zeros((h, w, 3), dtype=np.uint8)
            x0 = 250 + (t % 2) * 4
            y0 = 180 + (t % 2) * 4
            fr[y0 : y0 + 16, x0 : x0 + 16] = 255
            frames.append(fr)

        box, peak = compute_motion_crop_box(frames, zoom_frac=0.55, min_motion=5.0)
        x1, y1, x2, y2 = box
        self.assertGreater(peak, 5.0)
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, w)
        self.assertLessEqual(y2, h)
        self.assertLessEqual(x1, 250)
        self.assertGreaterEqual(x2, 270)
        self.assertLessEqual(y1, 180)
        self.assertGreaterEqual(y2, 200)

    def test_static_scene_falls_back_to_center_crop(self) -> None:
        h, w = 200, 300
        static_fr = np.full((h, w, 3), 80, dtype=np.uint8)
        frames = [static_fr.copy() for _ in range(16)]

        box, peak = compute_motion_crop_box(frames, zoom_frac=0.5, min_motion=5.0)
        self.assertEqual(peak, 0.0)
        x1, y1, x2, y2 = box
        self.assertEqual((x2 - x1, y2 - y1), (150, 100))
        self.assertEqual((x1, y1), (75, 50))

    def test_predict_chunk_tta_zoom_batched_forward(self) -> None:
        recorded: list[torch.Tensor] = []

        class DummyModel(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                recorded.append(x.detach().cpu())
                return torch.tensor([[0.0], [1.0], [-1.0]], device=x.device)

        h, w = 64, 64
        frames = []
        for t in range(16):
            fr = np.zeros((h, w, 3), dtype=np.uint8)
            fr[:, : w // 2, 0] = 200
            if t % 2 == 0:
                fr[10:20, 10:20, 1] = 220
            frames.append(fr)

        mean_t = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1, 1)
        std_t = torch.tensor([0.25, 0.25, 0.25]).view(3, 1, 1, 1)
        pf, pfl, pz, peak = predict_chunk_tta_zoom(
            DummyModel(),
            frames,
            img_size=32,
            mean_t=mean_t,
            std_t=std_t,
            device=torch.device("cpu"),
            zoom_frac=0.55,
            min_motion=5.0,
        )
        self.assertEqual(len(recorded), 1)
        batch = recorded[0]
        self.assertEqual(tuple(batch.shape), (3, 3, 16, 32, 32))
        self.assertTrue(torch.allclose(batch[1], torch.flip(batch[0], dims=[-1])))
        for p in (pf, pfl, pz):
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)
        self.assertGreaterEqual(peak, 0.0)

    def test_combine_tta_zoom_prob_gate(self) -> None:
        # Sotto zoom_gate -> solo media Flip-TTA
        self.assertAlmostEqual(
            combine_tta_zoom_prob(0.4, 0.6, 0.95, motion_peak=3.0, zoom_weight=0.25, zoom_gate=8.0),
            0.5,
            places=6,
        )
        # Sopra zoom_gate -> 0.75 * p_tta + 0.25 * p_zoom
        self.assertAlmostEqual(
            combine_tta_zoom_prob(0.4, 0.6, 0.9, motion_peak=12.0, zoom_weight=0.25, zoom_gate=8.0),
            0.75 * 0.5 + 0.25 * 0.9,
            places=6,
        )

    def test_compute_chunk_luma_chroma_dark_bright_ir(self) -> None:
        dark = [np.full((240, 320, 3), 20, dtype=np.uint8) for _ in range(4)]
        l_dark, c_dark = compute_chunk_luma_chroma(dark)
        self.assertAlmostEqual(l_dark, 20.0, delta=1.0)
        self.assertAlmostEqual(c_dark, 0.0, delta=0.5)

        ir = [np.full((240, 320, 3), 110, dtype=np.uint8) for _ in range(4)]
        l_ir, c_ir = compute_chunk_luma_chroma(ir)
        self.assertAlmostEqual(l_ir, 110.0, delta=1.0)
        self.assertAlmostEqual(c_ir, 0.0, delta=0.5)

        color_fr = np.zeros((240, 320, 3), dtype=np.uint8)
        color_fr[..., 0] = 200
        color_fr[..., 1] = 120
        color_fr[..., 2] = 60
        bright_color = [color_fr for _ in range(4)]
        l_col, c_col = compute_chunk_luma_chroma(bright_color)
        self.assertGreater(l_col, 100.0)
        self.assertGreater(c_col, 40.0)

    def test_combine_tta_zoom_prob_luma_and_chroma_gate(self) -> None:
        # Chunk buio (mean_luma=30 < 65) -> zoom disabilitato
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.2, 0.6, 0.95, motion_peak=12.0, zoom_weight=0.25, zoom_gate=8.0,
                mean_luma=30.0, luma_gate=65.0, mean_chroma=12.0, chroma_gate=3.0,
                night_skip_tta=False,
            ),
            0.4,
            places=6,
        )
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.2, 0.6, 0.95, motion_peak=12.0, zoom_weight=0.25, zoom_gate=8.0,
                mean_luma=30.0, luma_gate=65.0, mean_chroma=12.0, chroma_gate=3.0,
                night_skip_tta=True,
            ),
            0.2,
            places=6,
        )
        # Chunk IR luminoso (mean_luma=110, mean_chroma=1.0 < 3.0) -> zoom disabilitato
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.2, 0.6, 0.95, motion_peak=12.0, zoom_weight=0.25, zoom_gate=8.0,
                mean_luma=110.0, luma_gate=65.0, mean_chroma=1.0, chroma_gate=3.0,
                night_skip_tta=False,
            ),
            0.4,
            places=6,
        )
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.2, 0.6, 0.95, motion_peak=12.0, zoom_weight=0.25, zoom_gate=8.0,
                mean_luma=110.0, luma_gate=65.0, mean_chroma=1.0, chroma_gate=3.0,
                night_skip_tta=True,
            ),
            0.2,
            places=6,
        )
        # Chunk diurno a colori -> zoom attivo
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.2, 0.6, 0.9, motion_peak=12.0, zoom_weight=0.25, zoom_gate=8.0,
                mean_luma=120.0, luma_gate=65.0, mean_chroma=15.0, chroma_gate=3.0,
                night_skip_tta=True,
            ),
            0.75 * 0.4 + 0.25 * 0.9,
            places=6,
        )
        # Gate disattivati (0.0) -> retrocompatibile anche con mean_luma=20
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.2, 0.6, 0.9, motion_peak=12.0, zoom_weight=0.25, zoom_gate=8.0,
                mean_luma=20.0, luma_gate=0.0, mean_chroma=0.0, chroma_gate=0.0,
            ),
            0.75 * 0.4 + 0.25 * 0.9,
            places=6,
        )

    def test_predict_chunk_tta_zoom_skip_zoom(self) -> None:
        recorded: list[torch.Tensor] = []

        class DummyModel(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                recorded.append(x.detach().cpu())
                return torch.tensor([[0.0], [1.0]], device=x.device)

        frames = [np.full((64, 64, 3), 25, dtype=np.uint8) for _ in range(16)]
        mean_t = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1, 1)
        std_t = torch.tensor([0.25, 0.25, 0.25]).view(3, 1, 1, 1)
        pf, pfl, pz, peak = predict_chunk_tta_zoom(
            DummyModel(),
            frames,
            img_size=32,
            mean_t=mean_t,
            std_t=std_t,
            device=torch.device("cpu"),
            skip_zoom=True,
        )
        self.assertEqual(len(recorded), 1)
        self.assertEqual(tuple(recorded[0].shape), (2, 3, 16, 32, 32))
        self.assertEqual(peak, 0.0)
        self.assertAlmostEqual(pz, pf, places=6)
        self.assertGreaterEqual(pfl, 0.0)
        self.assertLessEqual(pfl, 1.0)

    def test_combine_tta_zoom_prob_boost_mode(self) -> None:
        # Boost positivo: p_zoom > p_tta -> 0.5 * p_tta + 0.5 * p_zoom
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.3, 0.5, 0.9, motion_peak=12.0, zoom_weight=0.0, zoom_gate=8.0, zoom_boost=True
            ),
            0.5 * 0.4 + 0.5 * 0.9,
            places=6,
        )
        # Boost non abbassa mai p_tta quando p_zoom < p_tta
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.7, 0.7, 0.2, motion_peak=12.0, zoom_weight=0.0, zoom_gate=8.0, zoom_boost=True
            ),
            0.7,
            places=6,
        )
        # Sotto zoom_gate -> p_tta
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.3, 0.5, 0.95, motion_peak=3.0, zoom_weight=0.0, zoom_gate=8.0, zoom_boost=True
            ),
            0.4,
            places=6,
        )
        # Rispetta chroma_gate (IR) sia con night_skip_tta=False che True
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.3, 0.5, 0.95, motion_peak=12.0, zoom_weight=0.0, zoom_gate=8.0,
                mean_luma=110.0, luma_gate=65.0, mean_chroma=1.0, chroma_gate=3.0,
                night_skip_tta=False, zoom_boost=True,
            ),
            0.4,
            places=6,
        )
        self.assertAlmostEqual(
            combine_tta_zoom_prob(
                0.3, 0.5, 0.95, motion_peak=12.0, zoom_weight=0.0, zoom_gate=8.0,
                mean_luma=110.0, luma_gate=65.0, mean_chroma=1.0, chroma_gate=3.0,
                night_skip_tta=True, zoom_boost=True,
            ),
            0.3,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
