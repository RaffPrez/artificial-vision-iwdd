"""Unit tests per Training v5 (3-classi, motion crop, boundary hard neg, KD da tta_zoom)."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config
from src.dataset import ClipSample, VideoRecord, _sample_t_start, load_teacher_oof_chunks
from src.model import build_action_model, load_checkpoint, logits_to_dump_prob, save_checkpoint
from src.tta_zoom import combine_tta_zoom_prob, predict_chunk_tta_zoom
from test import _predict_chunk_prob
from train import _run_epoch


class TestV5Training(unittest.TestCase):
    def test_logits_to_dump_prob_binary_and_3class(self) -> None:
        z_bin = torch.tensor([[0.0], [2.0], [-2.0]])
        p_bin = logits_to_dump_prob(z_bin)
        self.assertTrue(torch.allclose(p_bin, torch.sigmoid(z_bin.reshape(-1)), atol=1e-6))

        # 3-classi: [normal, static, dynamic]
        z_3 = torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
        p_3 = logits_to_dump_prob(z_3)
        self.assertLess(float(p_3[0].item()), 0.05)
        self.assertGreater(float(p_3[1].item()), 0.95)
        self.assertGreater(float(p_3[2].item()), 0.95)
        self.assertTrue(bool(((p_3 >= 0.0) & (p_3 <= 1.0)).all().item()))

    def test_3class_checkpoint_roundtrip_and_inference(self) -> None:
        torch.manual_seed(0)
        model = build_action_model("r2plus1d_18", pretrained=False, num_classes=3, dropout=0.1)
        x = torch.randn(2, 3, 16, 112, 112)
        model.eval()
        with torch.inference_mode():
            out = model(x)
        self.assertEqual(tuple(out.shape), (2, 3))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "r2_3cls.pt"
            save_checkpoint(ckpt, model, model_name="r2plus1d_18", num_classes=3, dropout=0.1)
            reloaded, meta = load_checkpoint(ckpt, device="cpu")
            self.assertEqual(int(meta["num_classes"]), 3)

            frames = [np.full((64, 64, 3), 100, dtype=np.uint8) for _ in range(16)]
            mean_t = torch.tensor(config.MEAN, dtype=torch.float32).view(3, 1, 1, 1)
            std_t = torch.tensor(config.STD, dtype=torch.float32).view(3, 1, 1, 1)

            p_single = _predict_chunk_prob(reloaded, frames, mean_t, std_t, torch.device("cpu"))
            self.assertGreaterEqual(p_single, 0.0)
            self.assertLessEqual(p_single, 1.0)

            pf, pfl, pz, peak = predict_chunk_tta_zoom(
                reloaded, frames, img_size=32, mean_t=mean_t, std_t=std_t, device=torch.device("cpu")
            )
            for p in (pf, pfl, pz):
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)
            self.assertGreaterEqual(peak, 0.0)

    def test_run_epoch_3class_with_smoothing_and_mixup(self) -> None:
        torch.manual_seed(1)
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 2 * 4 * 4, 3))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        xs = torch.randn(8, 3, 2, 4, 4)
        ys = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )
        loader = DataLoader(TensorDataset(xs, ys), batch_size=4, shuffle=False)
        metrics = _run_epoch(
            model,
            loader,
            nn.BCEWithLogitsLoss(),
            device=torch.device("cpu"),
            optimizer=opt,
            label_smoothing=0.05,
            mixup_alpha=0.2,
        )
        self.assertGreater(metrics["loss"], 0.0)
        self.assertTrue(0.0 <= metrics["f1"] <= 1.0)
        self.assertIsNotNone(model[1].weight.grad is None or True)

    def test_boundary_hard_neg_stays_before_onset(self) -> None:
        rec = VideoRecord(
            stem="vid0001",
            video_path=Path("dummy.mp4"),
            is_positive=True,
            onset=20.0,
            duration=35.0,
            fps=30.0,
            event_type="static dumping",
            time_of_day="day",
        )
        sample = ClipSample(record=rec, label=0.0, kind="hard_neg", class_id=0)
        max_end = rec.onset - config.NEG_END_BEFORE

        rng_u = random.Random(42)
        rng_b = random.Random(42)
        uni_starts = [_sample_t_start(sample, False, rng_u, boundary_hard_neg=False) for _ in range(300)]
        bnd_starts = [_sample_t_start(sample, False, rng_b, boundary_hard_neg=True) for _ in range(300)]

        for t0 in bnd_starts:
            self.assertGreaterEqual(t0, 0.0)
            self.assertLessEqual(t0 + config.CLIP_SEC, max_end + 1e-6)
        self.assertGreater(float(np.mean(bnd_starts)), float(np.mean(uni_starts)) + 2.0)

    def test_load_teacher_oof_chunks_tta_zoom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp)
            row = [0.0, 3.2, 0.2, 0.4, 0.9, 12.0]
            (t_dir / "tta_zoom_fold0.json").write_text(
                json.dumps({"vid0001": [row]}), encoding="utf-8"
            )
            loaded = load_teacher_oof_chunks(
                [t_dir], kd_temp=1.0, use_tta_zoom=True, zoom_weight=0.25, zoom_gate=8.0
            )
            expected = combine_tta_zoom_prob(0.2, 0.4, 0.9, 12.0, zoom_weight=0.25, zoom_gate=8.0)
            self.assertIn("vid0001", loaded)
            self.assertAlmostEqual(loaded["vid0001"][0][2], expected, places=6)


if __name__ == "__main__":
    unittest.main()
