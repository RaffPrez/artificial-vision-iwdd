"""Unit tests per Strada 1 (`eval_overlap_oof.py`): post-processing sovrapposto ed estrazione."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from eval_overlap_oof import (
    blend_overlapping_pair,
    evaluate_chunks_postproc,
    extract_overlapping_full_for_video,
)


def _write_synthetic_video(path: Path, n_frames: int = 60, fps: float = 10.0, size: tuple[int, int] = (32, 32)) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    try:
        for i in range(n_frames):
            val = int((i * 4) % 256)
            frame = np.full((size[1], size[0], 3), val, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class _TinyVideoModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(1, 2, 3, 4), keepdim=False).unsqueeze(-1) + self.bias


class TestOverlapOOF(unittest.TestCase):
    def test_postproc_spike_suppression_and_onset_rules(self) -> None:
        gt = {
            "norm_spike": {
                "label": "false",
                "timestamp": -1,
                "metadata": {"event_type": "normal", "time_of_day": "day"},
            },
            "pos_streak": {
                "label": "true",
                "timestamp": 5,
                "metadata": {"event_type": "static dumping", "time_of_day": "day"},
            },
        }
        chunks = {
            # Picco isolato sopra 0.50 in video normale
            "norm_spike": [
                (0.0, 3.2, 0.10),
                (1.6, 4.8, 0.80),
                (3.2, 6.4, 0.10),
                (4.8, 8.0, 0.10),
            ],
            # 2 chunk consecutivi sopra 0.50 (onset atteso: 6 con first, 8 con detect)
            "pos_streak": [
                (0.0, 3.2, 0.10),
                (1.6, 4.8, 0.20),
                (3.2, 6.4, 0.70),
                (4.8, 8.0, 0.85),
            ],
        }

        ev_k1 = {e.stem: e for e in evaluate_chunks_postproc(chunks, gt, threshold=0.50, persistence_k=1, smooth_prev=False)}
        self.assertEqual(ev_k1["norm_spike"].pred_timestamp, 4)  # floor(4.8), falso allarme con k=1
        self.assertEqual(ev_k1["norm_spike"].status, "false_alarm")

        ev_k2_first = {
            e.stem: e
            for e in evaluate_chunks_postproc(
                chunks, gt, threshold=0.50, persistence_k=2, smooth_prev=False,
                onset_rule="floor_end_of_first_chunk_in_streak",
            )
        }
        self.assertIsNone(ev_k2_first["norm_spike"].pred_timestamp)
        self.assertEqual(ev_k2_first["norm_spike"].status, "tn")
        self.assertEqual(ev_k2_first["pos_streak"].pred_timestamp, 6)  # floor(6.4)

        ev_k2_detect = {
            e.stem: e
            for e in evaluate_chunks_postproc(
                chunks, gt, threshold=0.50, persistence_k=2, smooth_prev=False,
                onset_rule="floor_end_of_detecting_chunk",
            )
        }
        self.assertEqual(ev_k2_detect["pos_streak"].pred_timestamp, 8)  # floor(8.0)

        ev_smooth = {
            e.stem: e
            for e in evaluate_chunks_postproc(chunks, gt, threshold=0.50, persistence_k=1, smooth_prev=True)
        }
        self.assertIsNone(ev_smooth["norm_spike"].pred_timestamp)  # 0.5*(0.10+0.80)=0.45 < 0.50

    def test_blend_overlapping_pair(self) -> None:
        ca = {"v1": [(0.0, 3.2, 0.8), (1.6, 4.8, 0.4), (3.2, 6.4, 0.9)]}
        cb = {"v1": [(0.0, 3.2, 0.2), (1.6, 4.8, 0.6)]}
        blended = blend_overlapping_pair(ca, cb, wa=0.6, wb=0.4)
        self.assertEqual(len(blended["v1"]), 2)
        self.assertAlmostEqual(blended["v1"][0][2], 0.6 * 0.8 + 0.4 * 0.2, places=6)
        self.assertAlmostEqual(blended["v1"][1][2], 0.6 * 0.4 + 0.4 * 0.6, places=6)

    def test_extract_overlapping_full_for_video_stride(self) -> None:
        model = _TinyVideoModel().eval()
        meta = {
            "config": {"clip_len": 16, "target_fps": 5.0, "img_size": 16},
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        }
        with tempfile.TemporaryDirectory() as tmp:
            vp = Path(tmp) / "tiny.mp4"
            _write_synthetic_video(vp, n_frames=160, fps=10.0)  # 16.0s

            c_32 = extract_overlapping_full_for_video(vp, model, meta, torch.device("cpu"), stride_sec=3.2)
            c_16 = extract_overlapping_full_for_video(vp, model, meta, torch.device("cpu"), stride_sec=1.6)

            self.assertGreater(len(c_16), len(c_32))
            self.assertGreaterEqual(len(c_16), len(c_32) * 2 - 2)
            for i in range(1, len(c_16)):
                self.assertGreater(c_16[i][0], c_16[i - 1][0])
                self.assertGreater(c_16[i][1], c_16[i - 1][1])
                self.assertTrue(0.0 <= c_16[i][2] <= 1.0)


if __name__ == "__main__":
    unittest.main()
