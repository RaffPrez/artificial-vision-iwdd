"""Test della suddivisione in fold stratificati (run_cv.make_stratified_folds)."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from run_cv import make_stratified_folds
from src.dataset import VideoRecord, _build_clip_samples
from train import ModelEMA, _run_epoch


def _rec(i: int, event: str, tod: str) -> VideoRecord:
    return VideoRecord(
        stem=f"vid{i:04d}", video_path=Path(f"vid{i:04d}.mp4"), is_positive=event != "normal",
        onset=3.0 if event != "normal" else -1.0, duration=10.0, fps=30.0,
        event_type=event, time_of_day=tod,
    )


class TestStratifiedFolds(unittest.TestCase):
    def setUp(self) -> None:
        recs, i = [], 0
        for event, tod, n in [
            ("normal", "day", 90), ("normal", "night", 10),
            ("static dumping", "day", 45), ("static dumping", "night", 5),
            ("dynamic dumping", "day", 47), ("dynamic dumping", "night", 3),
        ]:
            for _ in range(n):
                recs.append(_rec(i, event, tod))
                i += 1
        self.records = recs

    def test_partition_disjoint_and_complete(self) -> None:
        folds = make_stratified_folds(self.records, 5, seed=42)
        stems = [r.stem for f in folds for r in f]
        self.assertEqual(len(stems), len(set(stems)))
        self.assertEqual(set(stems), {r.stem for r in self.records})

    def test_balanced_sizes_and_strata(self) -> None:
        folds = make_stratified_folds(self.records, 5, seed=42)
        sizes = [len(f) for f in folds]
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        for f in folds:
            n_night = sum(r.time_of_day == "night" for r in f)
            self.assertGreaterEqual(n_night, 3)  # 18 notti su 5 fold
            self.assertLessEqual(n_night, 4)

    def test_deterministic_with_seed(self) -> None:
        a = make_stratified_folds(self.records, 5, seed=7)
        b = make_stratified_folds(self.records, 5, seed=7)
        self.assertEqual([[r.stem for r in f] for f in a], [[r.stem for r in f] for f in b])


class TestRobustRecipe(unittest.TestCase):
    def test_pos_per_video_train_vs_eval(self) -> None:
        recs = [_rec(0, "static dumping", "day"), _rec(1, "normal", "day")]
        train_samples = _build_clip_samples(recs, include_hard_negatives=True, is_train=True, pos_per_video=2)
        eval_samples = _build_clip_samples(recs, include_hard_negatives=True, is_train=False, pos_per_video=2)
        self.assertEqual(sum(1 for s in train_samples if s.kind == "pos"), 2)
        self.assertEqual(sum(1 for s in eval_samples if s.kind == "pos"), 1)

    def test_model_ema_and_mixup_run_epoch(self) -> None:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 2 * 4 * 4, 1))
        ema = ModelEMA(model, decay=0.9)
        for p in ema.module.parameters():
            self.assertFalse(p.requires_grad)

        before = ema.module[1].weight.detach().clone()
        x = torch.randn(8, 3, 2, 4, 4)
        y = torch.randint(0, 2, (8,)).float()
        loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=True)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        m = _run_epoch(
            model,
            loader,
            nn.BCEWithLogitsLoss(),
            torch.device("cpu"),
            optimizer=opt,
            label_smoothing=0.05,
            mixup_alpha=0.2,
            ema=ema,
        )
        self.assertIn("loss", m)
        after = ema.module[1].weight.detach()
        self.assertFalse(torch.allclose(before, after))


if __name__ == "__main__":
    unittest.main()
