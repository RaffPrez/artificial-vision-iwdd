"""Unit tests per DINOv2-Base Temporal (#2) e SigLIP-Base Temporal (#4)."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn


def _make_fake_transformers_module() -> types.ModuleType:
    mod = types.ModuleType("transformers")

    class FakeCfg:
        def __init__(self, **kwargs) -> None:
            self.hidden_size = int(kwargs.get("hidden_size", 32))
            self.num_hidden_layers = int(kwargs.get("num_hidden_layers", 6))
            self._data = dict(kwargs)
            self._data.setdefault("hidden_size", self.hidden_size)
            self._data.setdefault("num_hidden_layers", self.num_hidden_layers)

        @classmethod
        def from_dict(cls, cfg_dict: dict) -> "FakeCfg":
            return cls(**cfg_dict)

        def to_dict(self) -> dict:
            return dict(self._data)

    class FakeOut:
        def __init__(self, last_hidden_state: torch.Tensor, pooler_output: torch.Tensor | None = None) -> None:
            self.last_hidden_state = last_hidden_state
            self.pooler_output = pooler_output

    class FakeDinov2Model(nn.Module):
        def __init__(self, config: FakeCfg) -> None:
            super().__init__()
            self.config = config
            self.embeddings = nn.Linear(3, config.hidden_size)
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList(
                [nn.Linear(config.hidden_size, config.hidden_size) for _ in range(config.num_hidden_layers)]
            )
            self.layernorm = nn.LayerNorm(config.hidden_size)
            self.grad_ckpt_enabled = False
            self.grad_ckpt_kwargs: dict | None = None
            self.last_batch_frames = 0

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
            self.grad_ckpt_enabled = True
            self.grad_ckpt_kwargs = gradient_checkpointing_kwargs

        def gradient_checkpointing_disable(self) -> None:
            self.grad_ckpt_enabled = False

        @classmethod
        def from_pretrained(cls, _repo: str) -> "FakeDinov2Model":
            return cls(FakeCfg(hidden_size=32, num_hidden_layers=6))

        def forward(self, pixel_values: torch.Tensor) -> FakeOut:
            self.last_batch_frames = int(pixel_values.shape[0])
            # (B*T, 3, H, W) -> 1 CLS + 4 spatial patches
            p_flat = pixel_values.mean(dim=(2, 3)).unsqueeze(1).repeat(1, 5, 1)
            h = self.embeddings(p_flat)
            for blk in self.encoder.layer:
                h = torch.relu(blk(h))
            return FakeOut(self.layernorm(h))

    class FakeSiglipVisionModel(nn.Module):
        def __init__(self, config: FakeCfg) -> None:
            super().__init__()
            self.config = config
            self.vision_model = nn.Module()
            self.vision_model.embeddings = nn.Linear(3, config.hidden_size)
            self.vision_model.encoder = nn.Module()
            self.vision_model.encoder.layers = nn.ModuleList(
                [nn.Linear(config.hidden_size, config.hidden_size) for _ in range(config.num_hidden_layers)]
            )
            self.vision_model.post_layernorm = nn.LayerNorm(config.hidden_size)
            self.vision_model.head = nn.Linear(config.hidden_size, config.hidden_size)
            self.grad_ckpt_enabled = False
            self.grad_ckpt_kwargs: dict | None = None
            self.last_batch_frames = 0

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
            self.grad_ckpt_enabled = True
            self.grad_ckpt_kwargs = gradient_checkpointing_kwargs

        def gradient_checkpointing_disable(self) -> None:
            self.grad_ckpt_enabled = False

        @classmethod
        def from_pretrained(cls, _repo: str) -> "FakeSiglipVisionModel":
            return cls(FakeCfg(hidden_size=32, num_hidden_layers=6))

        def forward(self, pixel_values: torch.Tensor) -> FakeOut:
            self.last_batch_frames = int(pixel_values.shape[0])
            p_flat = pixel_values.mean(dim=(2, 3)).unsqueeze(1).repeat(1, 4, 1)
            h = self.vision_model.embeddings(p_flat)
            for blk in self.vision_model.encoder.layers:
                h = torch.relu(blk(h))
            seq = self.vision_model.post_layernorm(h)
            pooled = self.vision_model.head(seq.mean(dim=1))
            return FakeOut(seq, pooler_output=pooled)

    mod.Dinov2Config = FakeCfg
    mod.Dinov2Model = FakeDinov2Model
    mod.SiglipVisionConfig = FakeCfg
    mod.SiglipVisionModel = FakeSiglipVisionModel
    return mod


class TestTemporalVisionModels(unittest.TestCase):
    def test_registry_specs(self) -> None:
        from src.model import IMAGENET_MEAN, IMAGENET_STD, MODEL_REGISTRY, SIGLIP_MEAN, SIGLIP_STD

        d_spec = MODEL_REGISTRY["dinov2_base_temporal"]
        self.assertEqual(d_spec.family, "dinov2_temporal")
        self.assertEqual(d_spec.img_size, 224)
        self.assertEqual(d_spec.mean, IMAGENET_MEAN)
        self.assertEqual(d_spec.std, IMAGENET_STD)
        self.assertEqual(d_spec.hf_repo, "facebook/dinov2-base")

        s_spec = MODEL_REGISTRY["siglip_base_temporal"]
        self.assertEqual(s_spec.family, "siglip_temporal")
        self.assertEqual(s_spec.img_size, 224)
        self.assertEqual(s_spec.mean, SIGLIP_MEAN)
        self.assertEqual(s_spec.std, SIGLIP_STD)
        self.assertEqual(s_spec.hf_repo, "google/siglip-base-patch16-224")

    def _run_model_suite(self, name: str, is_siglip: bool) -> None:
        from src.model import (
            build_action_model,
            extract_features_and_logit,
            get_feature_dim,
            get_optimizer_param_groups,
            load_checkpoint,
            save_checkpoint,
            set_trainable_stage,
        )

        fake_tf = _make_fake_transformers_module()
        with patch.dict(sys.modules, {"transformers": fake_tf}):
            torch.manual_seed(0)
            model = build_action_model(name, pretrained=True, num_classes=1, dropout=0.1)
            self.assertEqual(get_feature_dim(model, name), 256)

            x = torch.randn(2, 3, 16, 16, 16)
            model.eval()
            with torch.inference_mode():
                feat, logit = extract_features_and_logit(model, name, x)
                direct = model(x)
            self.assertEqual(model.vision.last_batch_frames, 16)  # 2 * 8 frame (stride=2)
            self.assertEqual(tuple(feat.shape), (2, 256))
            self.assertEqual(tuple(logit.shape), (2, 1))
            self.assertTrue(torch.allclose(logit, direct, atol=1e-6))

            # Stage A: vision congelato ed eval(), temporal adapter + head trainable
            set_trainable_stage(model, name, "head")
            model.train(True)
            self.assertFalse(model.vision.training)
            self.assertTrue(model.temporal_encoder.training)
            self.assertTrue(model.head.training)
            self.assertFalse(model.vision.grad_ckpt_enabled)
            self.assertFalse(any(p.requires_grad for p in model.vision.parameters()))
            self.assertTrue(model.pos_emb.requires_grad)

            model(x).sum().backward()
            self.assertIsNotNone(model.pos_emb.grad)
            self.assertIsNotNone(model.head[1].weight.grad)
            model.zero_grad(set_to_none=True)

            # Stage B: ultimi 2 blocchi sbloccati + grad checkpointing attivo
            set_trainable_stage(model, name, "partial", unfreeze_blocks=2)
            model.train(True)
            self.assertTrue(model.vision.grad_ckpt_enabled)
            self.assertEqual(model.vision.grad_ckpt_kwargs, {"use_reentrant": False})

            layers = model.vision.vision_model.encoder.layers if is_siglip else model.vision.encoder.layer
            self.assertFalse(layers[3].training)
            self.assertTrue(layers[4].training)
            self.assertTrue(layers[5].training)

            groups = get_optimizer_param_groups(
                model, name, backbone_lr=4e-5, head_lr=2e-4, weight_decay=0.05, layer_decay=0.75
            )

            def _grp(param: nn.Parameter) -> dict:
                for g in groups:
                    if any(p is param for p in g["params"]):
                        return g
                raise AssertionError("Parametro mancante dai param_groups.")

            self.assertAlmostEqual(_grp(model.head[1].weight)["lr"], 2e-4, places=10)
            self.assertAlmostEqual(_grp(model.pos_emb)["lr"], 2e-4, places=10)
            self.assertEqual(_grp(model.pos_emb)["weight_decay"], 0.0)
            self.assertAlmostEqual(_grp(layers[5].weight)["lr"], 4e-5, places=10)
            self.assertAlmostEqual(_grp(layers[4].weight)["lr"], 4e-5 * 0.75, places=10)

            model.eval()
            with tempfile.TemporaryDirectory() as tmp:
                ckpt_path = Path(tmp) / f"{name}.pt"
                save_checkpoint(ckpt_path, model, model_name=name, dropout=0.1)

                def _forbid(*_a, **_kw):
                    raise AssertionError("load_checkpoint non deve mai chiamare from_pretrained!")

                fake_tf.Dinov2Model.from_pretrained = classmethod(_forbid)
                fake_tf.SiglipVisionModel.from_pretrained = classmethod(_forbid)
                reloaded, meta = load_checkpoint(ckpt_path, device="cpu")
                self.assertIn("hf_config", meta)
                with torch.inference_mode():
                    out_orig = model(x)
                    out_rel = reloaded(x)
                self.assertTrue(torch.allclose(out_orig, out_rel, atol=1e-6))

    def test_dinov2_base_temporal_full_suite(self) -> None:
        self._run_model_suite("dinov2_base_temporal", is_siglip=False)

    def test_siglip_base_temporal_full_suite(self) -> None:
        self._run_model_suite("siglip_base_temporal", is_siglip=True)


if __name__ == "__main__":
    unittest.main()
