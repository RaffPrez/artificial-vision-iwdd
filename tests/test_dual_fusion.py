"""Unit tests for DualS3DR2Plus1DFusion (Gated Residual Feature Fusion)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    import torchvision  # noqa: F401

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch/torchvision non disponibili in questo ambiente locale")
class TestDualFusionModel(unittest.TestCase):
    def test_residual_init_matches_weighted_logits(self) -> None:
        from src.model import build_action_model

        torch.manual_seed(0)
        model = build_action_model(
            name="dual_s3d_r2p1d",
            pretrained=False,
            num_classes=1,
            dropout=0.5,
            fusion_dim=64,
            branch_dropout=0.2,
            init_s3d_weight=0.6,
        )
        model.eval()
        x = torch.randn(2, 3, 16, 224, 224)
        with torch.inference_mode():
            out = model(x)
            _, logit_s3d = model._forward_s3d(x)
            _, logit_r2p = model._forward_r2p1d(x)
            expected = 0.6 * logit_s3d + 0.4 * logit_r2p

        self.assertEqual(tuple(out.shape), (2, 1))
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))
        self.assertIsNotNone(model.last_alpha)
        self.assertTrue(torch.allclose(model.last_alpha, torch.full((2, 1), 0.6), atol=1e-5))

    def test_stage_head_keeps_backbones_frozen_and_in_eval(self) -> None:
        from src.model import build_action_model, set_trainable_stage

        model = build_action_model(
            name="dual_s3d_r2p1d",
            pretrained=False,
            num_classes=1,
            dropout=0.5,
            fusion_dim=64,
            branch_dropout=0.2,
        )
        set_trainable_stage(model, "dual_s3d_r2p1d", "head")
        model.train(True)

        self.assertFalse(model.s3d.training)
        self.assertFalse(model.r2p1d.training)
        self.assertTrue(model.fusion.training)
        self.assertFalse(any(p.requires_grad for p in model.s3d.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.r2p1d.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.fusion.parameters()))

        x = torch.randn(2, 3, 16, 224, 224)
        out = model(x)
        loss = out.sum()
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.fusion.parameters()))
        self.assertTrue(all(p.grad is None for p in model.s3d.parameters()))
        self.assertTrue(all(p.grad is None for p in model.r2p1d.parameters()))

    def test_checkpoint_save_and_offline_reload(self) -> None:
        from src.model import build_action_model, load_checkpoint, save_checkpoint

        torch.manual_seed(42)
        model = build_action_model(
            name="dual_s3d_r2p1d",
            pretrained=False,
            num_classes=1,
            dropout=0.5,
            fusion_dim=96,
            branch_dropout=0.25,
        )
        model.eval()
        x = torch.randn(1, 3, 16, 224, 224)
        with torch.inference_mode():
            ref = model(x)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "dual_test.pt"
            save_checkpoint(
                ckpt_path,
                model,
                model_name="dual_s3d_r2p1d",
                num_classes=1,
                dropout=0.5,
                config_dict={"img_size": 224, "clip_len": 16, "target_fps": 5},
            )
            reloaded, meta = load_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(meta["model_name"], "dual_s3d_r2p1d")
            self.assertEqual(meta["img_size"], 224)
            self.assertEqual(meta["fusion_dim"], 96)
            self.assertTrue(math.isclose(meta["branch_dropout"], 0.25, rel_tol=1e-6))
            with torch.inference_mode():
                out = reloaded(x)
            self.assertTrue(torch.allclose(ref, out, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
