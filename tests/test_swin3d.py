"""Unit tests per Swin3D-B (`swin3d_b`) in src/model.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch


class TestSwin3DBSupport(unittest.TestCase):
    def test_registry_and_offline_roundtrip_stages(self) -> None:
        from src.model import (
            IMAGENET_MEAN,
            IMAGENET_STD,
            MODEL_REGISTRY,
            build_action_model,
            extract_features_and_logit,
            get_feature_dim,
            get_optimizer_param_groups,
            load_checkpoint,
            save_checkpoint,
            set_trainable_stage,
        )

        self.assertIn("swin3d_b", MODEL_REGISTRY)
        spec = MODEL_REGISTRY["swin3d_b"]
        self.assertEqual(spec.family, "swin3d")
        self.assertEqual(spec.img_size, 224)
        self.assertEqual(spec.head_attr, "head")
        self.assertEqual(spec.mean, IMAGENET_MEAN)
        self.assertEqual(spec.std, IMAGENET_STD)

        torch.manual_seed(0)
        model = build_action_model(name="swin3d_b", pretrained=False, num_classes=1, dropout=0.2)
        self.assertEqual(get_feature_dim(model, "swin3d_b"), 1024)

        # Stage A: solo norm + head addestrabili
        set_trainable_stage(model, "swin3d_b", "head")
        self.assertFalse(any(p.requires_grad for p in model.patch_embed.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.features.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.norm.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.head.parameters()))

        # Stage B: ultimi 2 blocchi di Stage 3 + PatchMerging3 + Stage 4 + norm + head
        set_trainable_stage(model, "swin3d_b", "partial")
        self.assertFalse(any(p.requires_grad for p in model.features[0].parameters()))
        self.assertFalse(any(p.requires_grad for p in model.features[4][0].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.features[4][-1].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.features[6].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.norm.parameters()))

        groups = get_optimizer_param_groups(
            model, "swin3d_b", backbone_lr=2e-5, head_lr=2e-4, weight_decay=0.05
        )
        norm_lrs = {g["lr"] for g in groups if any(p is model.norm.weight for p in g["params"])}
        self.assertEqual(norm_lrs, {2e-4})

        # Forward + extract_features_and_logit + roundtrip offline
        model.eval()
        x = torch.randn(1, 3, 16, 128, 128)
        with torch.inference_mode():
            feat, logit = extract_features_and_logit(model, "swin3d_b", x)
            direct = model(x)
        self.assertEqual(tuple(feat.shape), (1, 1024))
        self.assertTrue(torch.allclose(logit, direct, atol=1e-6))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "swin3d_test.pt"
            save_checkpoint(ckpt, model, model_name="swin3d_b", dropout=0.2)
            reloaded, meta = load_checkpoint(ckpt, device="cpu")
            self.assertEqual(meta["model_name"], "swin3d_b")
            with torch.inference_mode():
                out_reload = reloaded(x)
            self.assertTrue(torch.allclose(direct, out_reload, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
