"""Test della suddivisione in fold stratificati (run_cv.make_stratified_folds)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from eval_oof_pair import load_oof_json_chunks
from run_cv import make_stratified_folds
from src.dataset import VideoRecord, _build_clip_samples, load_teacher_oof_chunks, lookup_teacher_prob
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

    def test_run_epoch_grad_accum_partial_last_window(self) -> None:
        torch.manual_seed(1)
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 2 * 4 * 4, 1))
        before = model[1].weight.detach().clone()
        x = torch.randn(5, 3, 2, 4, 4)  # 5 sample, batch_size=2 -> 3 batch (finestra parziale finale = 1 batch)
        y = torch.randint(0, 2, (5,)).float()
        loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        m = _run_epoch(
            model,
            loader,
            nn.BCEWithLogitsLoss(),
            torch.device("cpu"),
            optimizer=opt,
            grad_accum=2,
        )
        self.assertTrue(torch.isfinite(torch.tensor(m["loss"])))
        self.assertFalse(torch.allclose(before, model[1].weight.detach()))

    def test_lookup_teacher_prob_and_load_oof_chunks(self) -> None:
        chunks = [(0.0, 3.2, 0.2), (3.2, 6.4, 0.8)]
        # Match esatto sul primo chunk
        self.assertAlmostEqual(lookup_teacher_prob(chunks, 0.0, clip_sec=3.2), 0.2, places=5)
        # Overlap 50/50 tra chunk 0 e chunk 1 -> media 0.5
        self.assertAlmostEqual(lookup_teacher_prob(chunks, 1.6, clip_sec=3.2), 0.5, places=5)
        # Fuori intervallo -> fallback al chunk piu' vicino (chunk 1)
        self.assertAlmostEqual(lookup_teacher_prob(chunks, 10.0, clip_sec=3.2), 0.8, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "t1"
            d2 = Path(tmp) / "t2"
            d1.mkdir()
            d2.mkdir()
            torch.save(
                {
                    "vid0001": {
                        "base_logits": torch.tensor([[1.5], [-1.5]]),
                        "t_starts": [0.0, 3.2],
                        "t_ends": [3.2, 6.4],
                    }
                },
                d1 / "oof_features.pt",
            )
            torch.save(
                {
                    "vid0001": {
                        "base_logits": torch.tensor([[0.0], [1.5]]),
                        "t_starts": [0.0, 3.2],
                        "t_ends": [3.2, 6.4],
                    }
                },
                d2 / "oof_features.pt",
            )
            blended = load_teacher_oof_chunks([d1, d2], teacher_weights=[0.75, 0.25], kd_temp=1.5)
            self.assertIn("vid0001", blended)
            p0_expected = 0.75 * float(torch.sigmoid(torch.tensor(1.5 / 1.5))) + 0.25 * 0.5
            self.assertAlmostEqual(blended["vid0001"][0][2], p0_expected, places=5)

    def test_load_oof_json_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cv_dir = Path(tmp)
            (cv_dir / "oof_fold0.json").write_text(
                json.dumps({"vid0001": [[0.0, 3.2, 0.25], [3.2, 6.4, 0.75]]}),
                encoding="utf-8",
            )
            (cv_dir / "oof_fold1.json").write_text(
                json.dumps({"vid0002": [[0.0, 3.2, 0.60]]}),
                encoding="utf-8",
            )
            chunks, fold_of = load_oof_json_chunks(cv_dir, folds=2)
            self.assertEqual(set(chunks), {"vid0001", "vid0002"})
            self.assertEqual(fold_of, {"vid0001": 0, "vid0002": 1})
            self.assertEqual(chunks["vid0001"][1], (3.2, 6.4, 0.75))


if __name__ == "__main__":
    unittest.main()
