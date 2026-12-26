"""Unit tests per CausalLSTRHead (LSTR-lite OAD), checkpoint offline, TTA+Zoom feature e test.py."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torch.nn as nn

from run_oad_cv import OAD_VARIANTS, train_oad_model
from src.oad_head import (
    CausalLSTRHead,
    compute_oad_mil_loss,
    load_oad_checkpoint,
    save_oad_checkpoint,
)
from src.postprocess import OnlineDumpingPostprocessor
from src.tta_zoom import (
    _clip_to_tensor,
    predict_chunk_tta_zoom,
    predict_chunk_tta_zoom_with_feature,
)
import test as infer_test


class _MockFeatureModel(nn.Module):
    """Tiny deterministic model exposing extract_features() and head() for CPU tests."""

    def __init__(self, feat_dim: int, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(3, feat_dim)
        self.head = nn.Linear(feat_dim, 1)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(feat_dim, 3, generator=gen) * 0.2)
            self.proj.bias.copy_(torch.randn(feat_dim, generator=gen) * 0.1)
            self.head.weight.copy_(torch.randn(1, feat_dim, generator=gen) * 0.3)
            self.head.bias.copy_(torch.randn(1, generator=gen) * 0.1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3, 4))
        return torch.tanh(self.proj(pooled))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


class TestOADHead(unittest.TestCase):
    def test_zero_init_matches_e19_exact(self) -> None:
        torch.manual_seed(0)
        head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.0)
        head.eval()
        fa = torch.randn(2, 6, 16)
        fb = torch.randn(2, 6, 12)
        za = torch.randn(2, 6)
        zb = torch.randn(2, 6)
        with torch.inference_mode():
            probs = torch.sigmoid(head(fa, fb, za, zb))
            expected = 0.5 * torch.sigmoid(za) + 0.5 * torch.sigmoid(zb)
        self.assertTrue(torch.allclose(probs, expected, atol=1e-5))

    def test_strict_causality(self) -> None:
        torch.manual_seed(1)
        head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.0)
        # Attiva i pesi residui cosi' la causalita' viene testata davvero
        with torch.no_grad():
            head.res_mlp[-1].weight.normal_(0.0, 0.2)
            head.res_mlp[-1].bias.fill_(0.05)
        head.eval()

        fa1 = torch.randn(2, 7, 16)
        fb1 = torch.randn(2, 7, 12)
        za1 = torch.randn(2, 7)
        zb1 = torch.randn(2, 7)

        fa2, fb2, za2, zb2 = fa1.clone(), fb1.clone(), za1.clone(), zb1.clone()
        fa2[:, 3:] += torch.randn_like(fa2[:, 3:]) * 5.0
        fb2[:, 3:] += torch.randn_like(fb2[:, 3:]) * 5.0
        za2[:, 3:] += 4.0
        zb2[:, 3:] -= 4.0

        with torch.inference_mode():
            y1 = head(fa1, fb1, za1, zb1)
            y2 = head(fa2, fb2, za2, zb2)
        self.assertTrue(torch.allclose(y1[:, :3], y2[:, :3], atol=1e-5))
        self.assertFalse(torch.allclose(y1[:, 3:], y2[:, 3:], atol=1e-3))

    def test_streaming_step_matches_forward(self) -> None:
        torch.manual_seed(2)
        head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.0)
        with torch.no_grad():
            head.res_mlp[-1].weight.normal_(0.0, 0.25)
            head.res_mlp[-1].bias.fill_(-0.1)
        head.eval()

        fa = torch.randn(2, 6, 16)
        fb = torch.randn(2, 6, 12)
        za = torch.randn(2, 6)
        zb = torch.randn(2, 6)

        with torch.inference_mode():
            seq_out = head(fa, fb, za, zb)
            state = head.init_state()
            step_outs = []
            for t in range(6):
                yt, state = head.step(fa[:, t], fb[:, t], za[:, t], zb[:, t], state)
                step_outs.append(yt)
            stacked = torch.stack(step_outs, dim=1)
        self.assertTrue(torch.allclose(seq_out, stacked, atol=1e-5))

    def test_mil_ranking_loss_gradients(self) -> None:
        torch.manual_seed(3)
        head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.2)
        head.train()
        seqs = [
            (torch.randn(1, 6, 16), torch.randn(1, 6, 12), torch.randn(1, 6), torch.randn(1, 6)),
            (torch.randn(1, 2, 16), torch.randn(1, 2, 12), torch.randn(1, 2), torch.randn(1, 2)),
            (torch.randn(1, 5, 16), torch.randn(1, 5, 12), torch.randn(1, 5), torch.randn(1, 5)),
            (torch.randn(1, 4, 16), torch.randn(1, 4, 12), torch.randn(1, 4), torch.randn(1, 4)),
        ]
        metas = [
            {"t_starts": [0.0, 3.2, 6.4, 9.6, 12.8, 16.0], "t_ends": [3.2, 6.4, 9.6, 12.8, 16.0, 19.2], "is_pos": True, "onset": 13.0},
            {"t_starts": [0.0, 3.2], "t_ends": [3.2, 6.4], "is_pos": True, "onset": 2.0},
            {"t_starts": [0.0, 3.2, 6.4, 9.6, 12.8], "t_ends": [3.2, 6.4, 9.6, 12.8, 16.0], "is_pos": False, "onset": -1.0},
            {"t_starts": [0.0, 3.2, 6.4, 9.6], "t_ends": [3.2, 6.4, 9.6, 12.8], "is_pos": False, "onset": -1.0},
        ]
        logits = [head(fa, fb, za, zb).squeeze(0) for fa, fb, za, zb in seqs]
        loss = compute_oad_mil_loss(logits, metas)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(head.res_mlp[-1].weight.grad)
        self.assertTrue(torch.isfinite(head.res_mlp[-1].weight.grad).all())
        self.assertGreater(float(head.res_mlp[-1].weight.grad.abs().sum().item()), 0.0)

    def test_save_and_load_oad_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(4)
        head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=24, n_heads=2, short_window=3, dropout=0.2)
        with torch.no_grad():
            head.res_mlp[-1].weight.normal_(0.0, 0.2)
            head.res_mlp[-1].bias.fill_(0.05)
        head.eval()

        fa = torch.randn(1, 5, 16)
        fb = torch.randn(1, 5, 12)
        za = torch.randn(1, 5)
        zb = torch.randn(1, 5)
        with torch.inference_mode():
            expected = head(fa, fb, za, zb)

        meta_in = {"variant": "LSTR-MIL-d48", "train_videos": 400, "zoom_weight": 0.25}
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "nested" / "lstr_test.pt"
            saved = save_oad_checkpoint(ckpt_path, head, meta=meta_in)
            self.assertTrue(saved.is_file())
            loaded, meta_out = load_oad_checkpoint(saved, device="cpu")
            self.assertEqual(meta_out, meta_in)
            with torch.inference_mode():
                got = loaded(fa, fb, za, zb)
            self.assertTrue(torch.allclose(got, expected, atol=1e-6))

    def test_predict_chunk_tta_zoom_with_feature_matches_base(self) -> None:
        model = _MockFeatureModel(feat_dim=16, seed=7).eval()
        rng = np.random.default_rng(7)
        frames = [rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8) for _ in range(16)]
        mean_t = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1, 1)
        std_t = torch.tensor([0.25, 0.25, 0.25], dtype=torch.float32).view(3, 1, 1, 1)
        device = torch.device("cpu")

        full_clip = [cv2.resize(fr, (32, 32), interpolation=cv2.INTER_AREA) for fr in frames]
        full_t = _clip_to_tensor(full_clip, mean_t, std_t, device)
        with torch.inference_mode():
            expected_feat = model.extract_features(full_t)[0]

        for skip_zoom in (False, True):
            base = predict_chunk_tta_zoom(
                model, frames, img_size=32, mean_t=mean_t, std_t=std_t, device=device, skip_zoom=skip_zoom
            )
            pf, pfl, pz, peak, feat = predict_chunk_tta_zoom_with_feature(
                model, frames, img_size=32, mean_t=mean_t, std_t=std_t, device=device, skip_zoom=skip_zoom
            )
            self.assertAlmostEqual(pf, base[0], places=6)
            self.assertAlmostEqual(pfl, base[1], places=6)
            self.assertAlmostEqual(pz, base[2], places=6)
            self.assertAlmostEqual(peak, base[3], places=6)
            self.assertTrue(torch.allclose(feat, expected_feat, atol=1e-5))

    def test_streaming_inference_with_oad_head_zero_init_and_blend(self) -> None:
        m_a = _MockFeatureModel(feat_dim=16, seed=10).eval()
        m_b = _MockFeatureModel(feat_dim=12, seed=20).eval()
        meta_a = {"config": {"clip_len": 16, "target_fps": 5.0, "img_size": 32, "stride_sec": 3.2}, "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
        meta_b = {"config": {"clip_len": 16, "target_fps": 5.0, "img_size": 24, "stride_sec": 3.2}, "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
        ensemble = [(m_a, meta_a, 1.0), (m_b, meta_b, 1.0)]
        device = torch.device("cpu")

        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "synth.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 5.0, (64, 48))
            rng = np.random.default_rng(123)
            for i in range(34):
                frame = np.full((48, 64, 3), (i * 5) % 255, dtype=np.uint8)
                x0 = (i * 3) % 40
                frame[10:26, x0 : x0 + 16] = rng.integers(50, 250, size=(16, 16, 3), dtype=np.uint8)
                writer.write(frame)
            writer.release()

            pp = OnlineDumpingPostprocessor(threshold=0.99, persistence_k=1)
            _, dec_base = infer_test.analyze_video_streaming(
                video_path=video_path, model=None, meta=None, device=device, postprocessor=pp,
                ensemble=ensemble, tta_zoom_weight=0.25, tta_zoom_only_first=True,
            )
            self.assertGreaterEqual(len(dec_base), 2)

            zero_head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.0).eval()
            _, dec_zero = infer_test.analyze_video_streaming(
                video_path=video_path, model=None, meta=None, device=device, postprocessor=pp,
                ensemble=ensemble, tta_zoom_weight=0.25, tta_zoom_only_first=True,
                oad_head=zero_head, oad_blend=1.0,
            )
            self.assertEqual(len(dec_zero), len(dec_base))
            for db, dz in zip(dec_base, dec_zero):
                self.assertAlmostEqual(dz.raw_prob, db.raw_prob, places=4)

            active_head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.0).eval()
            with torch.no_grad():
                active_head.res_mlp[-1].weight.normal_(0.0, 0.3)
                active_head.res_mlp[-1].bias.fill_(0.8)

            _, dec_oad_1 = infer_test.analyze_video_streaming(
                video_path=video_path, model=None, meta=None, device=device, postprocessor=pp,
                ensemble=ensemble, tta_zoom_weight=0.25, tta_zoom_only_first=True,
                oad_head=active_head, oad_blend=1.0,
            )
            _, dec_oad_2 = infer_test.analyze_video_streaming(
                video_path=video_path, model=None, meta=None, device=device, postprocessor=pp,
                ensemble=ensemble, tta_zoom_weight=0.25, tta_zoom_only_first=True,
                oad_head=active_head, oad_blend=1.0,
            )
            _, dec_blend = infer_test.analyze_video_streaming(
                video_path=video_path, model=None, meta=None, device=device, postprocessor=pp,
                ensemble=ensemble, tta_zoom_weight=0.25, tta_zoom_only_first=True,
                oad_head=active_head, oad_blend=0.5,
            )
            for d1, d2, db, dbl in zip(dec_oad_1, dec_oad_2, dec_base, dec_blend):
                # Verifica reset pulito dello stato tra video consecutivi
                self.assertAlmostEqual(d1.raw_prob, d2.raw_prob, places=6)
                expected_blend = 0.5 * d1.raw_prob + 0.5 * db.raw_prob
                self.assertAlmostEqual(dbl.raw_prob, expected_blend, places=4)

    def test_train_oad_model_smoke(self) -> None:
        torch.manual_seed(5)
        data = {
            f"v{i}": {
                "feat_vj": torch.randn(4, 16, dtype=torch.float16),
                "feat_vm": torch.randn(4, 12, dtype=torch.float16),
                "p_vj": torch.full((4,), 0.7 if i < 2 else 0.2, dtype=torch.float32),
                "p_vm": torch.full((4,), 0.6 if i < 2 else 0.3, dtype=torch.float32),
                "t_starts": [0.0, 3.2, 6.4, 9.6],
                "t_ends": [3.2, 6.4, 9.6, 12.8],
                "fold": i % 2,
            }
            for i in range(4)
        }
        gt = {
            "v0": {"label": "true", "timestamp": 6.5},
            "v1": {"label": "true", "timestamp": 3.0},
            "v2": {"label": "false", "timestamp": -1},
            "v3": {"label": "false", "timestamp": -1},
        }
        cfg = dict(OAD_VARIANTS["LSTR-MIL-d48"])
        cfg["d_model"] = 16
        model = train_oad_model(
            tr_stems=sorted(data),
            data=data,
            gt=gt,
            dim_a=16,
            dim_b=12,
            seed=42,
            epochs=2,
            batch_videos=2,
            lr=1e-3,
            device=torch.device("cpu"),
            cfg=cfg,
            verbose=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = save_oad_checkpoint(Path(tmp) / "smoke.pt", model, meta={"variant": "smoke"})
            loaded, meta = load_oad_checkpoint(p, device="cpu")
            self.assertEqual(meta["variant"], "smoke")
            for param in loaded.parameters():
                self.assertTrue(torch.isfinite(param).all())

    def test_default_champion_e30_resolution_and_e19_fallback(self) -> None:
        import config

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            p_vj = wdir / infer_test.CHAMPION_E19_WEIGHTS[0]
            p_vm = wdir / infer_test.CHAMPION_E19_WEIGHTS[1]
            p_oad = wdir / infer_test.CHAMPION_E30_OAD_HEAD
            p_vj.write_bytes(b"vj")
            p_vm.write_bytes(b"vm")
            p_oad.write_bytes(b"oad")

            with patch.object(config, "WEIGHTS_DIR", wdir):
                pair = infer_test.resolve_action_weights_list(None)
                args_def = argparse.Namespace(
                    weights=None, oad_head=None, oad_blend=1.0, threshold=None, no_oad=False
                )
                self.assertEqual(
                    infer_test.resolve_default_oad_and_threshold(args_def, pair),
                    (p_oad, 1.0, 0.65),
                )

                args_thr = argparse.Namespace(
                    weights=None, oad_head=None, oad_blend=1.0, threshold=0.50, no_oad=False
                )
                self.assertEqual(
                    infer_test.resolve_default_oad_and_threshold(args_thr, pair),
                    (p_oad, 1.0, 0.50),
                )

                args_no_oad = argparse.Namespace(
                    weights=None, oad_head=None, oad_blend=1.0, threshold=None, no_oad=True
                )
                self.assertEqual(
                    infer_test.resolve_default_oad_and_threshold(args_no_oad, pair),
                    (None, 1.0, 0.50),
                )

                args_exp = argparse.Namespace(
                    weights=[str(p_vj), str(p_vm)],
                    oad_head=None,
                    oad_blend=1.0,
                    threshold=None,
                    no_oad=False,
                )
                self.assertEqual(
                    infer_test.resolve_default_oad_and_threshold(args_exp, pair),
                    (None, 1.0, 0.50),
                )

                p_oad.unlink()
                self.assertEqual(
                    infer_test.resolve_default_oad_and_threshold(args_def, pair),
                    (None, 1.0, 0.50),
                )

        with tempfile.TemporaryDirectory() as tmp2:
            wdir2 = Path(tmp2)
            (wdir2 / infer_test.CHAMPION_E30_OAD_HEAD).write_bytes(b"oad")
            p_other = wdir2 / "custom_backbone.pt"
            p_other.write_bytes(b"bb")
            with patch.object(config, "WEIGHTS_DIR", wdir2):
                self.assertEqual(infer_test.resolve_action_weights(None), p_other)


if __name__ == "__main__":
    unittest.main()
