"""Unit tests per VJEPA2ActionModel, registry, LLRD e checkpoint offline."""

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
    """Costruisce un finto modulo transformers per testare V-JEPA 2 senza rete/pacchetto."""
    mod = types.ModuleType("transformers")

    class FakeVJEPA2Config:
        def __init__(self, **kwargs) -> None:
            self.hidden_size = int(kwargs.get("hidden_size", 32))
            self.num_hidden_layers = int(kwargs.get("num_hidden_layers", 6))
            self.num_attention_heads = int(kwargs.get("num_attention_heads", 4))
            self.crop_size = int(kwargs.get("crop_size", 256))
            self.frames_per_clip = int(kwargs.get("frames_per_clip", 16))
            self.num_labels = int(kwargs.get("num_labels", 1))
            self._data = dict(kwargs)
            self._data.setdefault("model_type", "vjepa2")
            self._data.setdefault("hidden_size", self.hidden_size)
            self._data.setdefault("num_hidden_layers", self.num_hidden_layers)
            self._data.setdefault("num_attention_heads", self.num_attention_heads)
            self._data.setdefault("crop_size", self.crop_size)
            self._data.setdefault("frames_per_clip", self.frames_per_clip)
            self._data.setdefault("num_labels", self.num_labels)

        @classmethod
        def from_dict(cls, cfg_dict: dict) -> "FakeVJEPA2Config":
            return cls(**cfg_dict)

        def to_dict(self) -> dict:
            return dict(self._data)

    class FakeEncoder(nn.Module):
        def __init__(self, hidden_size: int, n_layers: int) -> None:
            super().__init__()
            self.embeddings = nn.Linear(3, hidden_size)
            self.layer = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(n_layers)])
            self.layernorm = nn.LayerNorm(hidden_size)

    class FakeOutput:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    class FakeVJEPA2Model(nn.Module):
        def __init__(self, config: FakeVJEPA2Config) -> None:
            super().__init__()
            self.config = config
            self.encoder = FakeEncoder(config.hidden_size, config.num_hidden_layers)
            self.grad_ckpt_enabled = False
            self.grad_ckpt_kwargs: dict | None = None
            self.last_skip_predictor: bool | None = None

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
            self.grad_ckpt_enabled = True
            self.grad_ckpt_kwargs = gradient_checkpointing_kwargs

        def gradient_checkpointing_disable(self) -> None:
            self.grad_ckpt_enabled = False

        def forward(
            self,
            pixel_values_videos: torch.Tensor,
            skip_predictor: bool = False,
        ) -> FakeOutput:
            assert pixel_values_videos.ndim == 5 and pixel_values_videos.shape[2] == 3
            self.last_skip_predictor = skip_predictor
            pooled_spatial = pixel_values_videos.mean(dim=(3, 4))  # (B, T, 3)
            h = self.encoder.embeddings(pooled_spatial)
            for blk in self.encoder.layer:
                h = torch.relu(blk(h))
            return FakeOutput(self.encoder.layernorm(h))

    class FakeAttentivePooler(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.proj = nn.Linear(hidden_size, hidden_size)

        def forward(self, seq: torch.Tensor) -> torch.Tensor:
            # Simula output (B, 1, H) per verificare la squeeze automatica
            return self.proj(seq.mean(dim=1, keepdim=True))

    class FakeVJEPA2ForVideoClassification(nn.Module):
        def __init__(self, config: FakeVJEPA2Config) -> None:
            super().__init__()
            self.config = config
            self.vjepa2 = FakeVJEPA2Model(config)
            self.pooler = FakeAttentivePooler(config.hidden_size)
            self.classifier = nn.Linear(config.hidden_size, config.num_labels)

        @classmethod
        def from_pretrained(cls, repo: str) -> "FakeVJEPA2ForVideoClassification":
            cfg = FakeVJEPA2Config(hidden_size=32, num_hidden_layers=6, num_labels=174)
            out = cls(cfg)
            out.loaded_repo = repo
            return out

    mod.VJEPA2Config = FakeVJEPA2Config
    mod.VJEPA2ForVideoClassification = FakeVJEPA2ForVideoClassification
    return mod


class TestVJEPA2Support(unittest.TestCase):
    def test_registry_spec(self) -> None:
        from src.model import IMAGENET_MEAN, IMAGENET_STD, MODEL_REGISTRY

        self.assertIn("vjepa2_vitl_ssv2", MODEL_REGISTRY)
        spec = MODEL_REGISTRY["vjepa2_vitl_ssv2"]
        self.assertEqual(spec.family, "vjepa2")
        self.assertEqual(spec.img_size, 256)
        self.assertEqual(spec.head_attr, "head")
        self.assertEqual(spec.mean, IMAGENET_MEAN)
        self.assertEqual(spec.std, IMAGENET_STD)
        self.assertEqual(spec.hf_repo, "facebook/vjepa2-vitl-fpc16-256-ssv2")

    def test_stages_pooler_only_and_partial_unfreeze(self) -> None:
        from src.model import build_action_model, get_feature_dim, set_trainable_stage

        fake_tf = _make_fake_transformers_module()
        with patch.dict(sys.modules, {"transformers": fake_tf}):
            torch.manual_seed(0)
            model = build_action_model(
                name="vjepa2_vitl_ssv2", pretrained=True, num_classes=1, dropout=0.2
            )
            self.assertEqual(get_feature_dim(model, "vjepa2_vitl_ssv2"), 32)

            x = torch.randn(2, 3, 16, 24, 24)

            # Stage A (head): solo head trainable, vjepa2 e pooler congelati ed eval(), grad ckpt off
            set_trainable_stage(model, "vjepa2_vitl_ssv2", "head")
            model.train(True)
            self.assertFalse(model.vjepa2.training)
            self.assertFalse(model.pooler.training)
            self.assertTrue(model.head.training)
            self.assertFalse(model.vjepa2.grad_ckpt_enabled)
            self.assertFalse(any(p.requires_grad for p in model.vjepa2.parameters()))
            self.assertFalse(any(p.requires_grad for p in model.pooler.parameters()))
            self.assertTrue(all(p.requires_grad for p in model.head.parameters()))

            model(x).sum().backward()
            self.assertTrue(model.vjepa2.last_skip_predictor)
            self.assertTrue(all(p.grad is None for p in model.vjepa2.parameters()))
            self.assertTrue(all(p.grad is None for p in model.pooler.parameters()))
            self.assertTrue(all(p.grad is not None for p in model.head.parameters()))
            model.zero_grad(set_to_none=True)

            # Stage B (unfreeze_blocks=0): pure attentive-probe (head + pooler), vjepa2 congelato
            set_trainable_stage(model, "vjepa2_vitl_ssv2", "partial", unfreeze_blocks=0)
            model.train(True)
            self.assertFalse(model.vjepa2.training)
            self.assertTrue(model.pooler.training)
            self.assertTrue(model.head.training)
            self.assertFalse(model.vjepa2.grad_ckpt_enabled)

            model(x).sum().backward()
            self.assertTrue(all(p.grad is None for p in model.vjepa2.parameters()))
            self.assertTrue(all(p.grad is not None for p in model.pooler.parameters()))
            self.assertTrue(all(p.grad is not None for p in model.head.parameters()))
            model.zero_grad(set_to_none=True)

            # Stage B (unfreeze_blocks=2): head + pooler + ultimi 2 blocchi + layernorm, grad ckpt attivo
            set_trainable_stage(model, "vjepa2_vitl_ssv2", "partial", unfreeze_blocks=2)
            model.train(True)
            self.assertTrue(model.vjepa2.grad_ckpt_enabled)
            self.assertEqual(model.vjepa2.grad_ckpt_kwargs, {"use_reentrant": False})
            self.assertFalse(model.vjepa2.encoder.layer[0].training)
            self.assertFalse(model.vjepa2.encoder.layer[3].training)
            self.assertTrue(model.vjepa2.encoder.layer[4].training)
            self.assertTrue(model.vjepa2.encoder.layer[5].training)
            self.assertTrue(all(p.requires_grad for p in model.vjepa2.encoder.layernorm.parameters()))

            model(x).sum().backward()
            self.assertIsNone(model.vjepa2.encoder.layer[0].weight.grad)
            self.assertIsNotNone(model.vjepa2.encoder.layer[4].weight.grad)
            self.assertIsNotNone(model.vjepa2.encoder.layer[5].weight.grad)
            self.assertIsNotNone(model.pooler.proj.weight.grad)

    def test_llrd_param_groups_and_offline_checkpoint_roundtrip(self) -> None:
        from src.model import (
            build_action_model,
            extract_features_and_logit,
            get_optimizer_param_groups,
            load_checkpoint,
            save_checkpoint,
            set_trainable_stage,
        )

        fake_tf = _make_fake_transformers_module()
        with patch.dict(sys.modules, {"transformers": fake_tf}):
            torch.manual_seed(1)
            model = build_action_model(
                name="vjepa2_vitl_ssv2", pretrained=True, num_classes=1, dropout=0.2
            )
            set_trainable_stage(model, "vjepa2_vitl_ssv2", "partial", unfreeze_blocks=2)

            groups = get_optimizer_param_groups(
                model,
                "vjepa2_vitl_ssv2",
                backbone_lr=3e-5,
                head_lr=2e-4,
                weight_decay=0.05,
                layer_decay=0.75,
            )

            def _lr_for(param: nn.Parameter) -> float:
                for g in groups:
                    if any(p is param for p in g["params"]):
                        return float(g["lr"])
                raise AssertionError("Parametro mancante dai param_groups.")

            self.assertAlmostEqual(_lr_for(model.head[1].weight), 2e-4, places=10)
            self.assertAlmostEqual(_lr_for(model.pooler.proj.weight), 3e-5, places=10)
            self.assertAlmostEqual(_lr_for(model.vjepa2.encoder.layer[5].weight), 3e-5 * 0.75, places=10)
            self.assertAlmostEqual(_lr_for(model.vjepa2.encoder.layer[4].weight), 3e-5 * (0.75 ** 2), places=10)
            self.assertAlmostEqual(_lr_for(model.vjepa2.encoder.layernorm.weight), 3e-5 * 0.75, places=10)

            x = torch.randn(2, 3, 16, 24, 24)
            model.eval()
            with torch.inference_mode():
                feat, logit = extract_features_and_logit(model, "vjepa2_vitl_ssv2", x)
                direct = model(x)
            self.assertEqual(tuple(feat.shape), (2, 32))
            self.assertTrue(torch.allclose(logit, direct, atol=1e-6))

            with tempfile.TemporaryDirectory() as tmp:
                ckpt_path = Path(tmp) / "vjepa2_test.pt"
                save_checkpoint(ckpt_path, model, model_name="vjepa2_vitl_ssv2", dropout=0.2)

                def _forbid_download(*_a, **_kw):
                    raise AssertionError("load_checkpoint non deve mai chiamare from_pretrained!")

                fake_tf.VJEPA2ForVideoClassification.from_pretrained = classmethod(_forbid_download)
                reloaded, meta = load_checkpoint(ckpt_path, device="cpu")
                self.assertIn("hf_config", meta)
                self.assertNotIn("state_dict", meta)
                with torch.inference_mode():
                    out_reload = reloaded(x)
                self.assertTrue(torch.allclose(direct, out_reload, atol=1e-6))

                # Verifica che half=True su CPU resti in float32 senza errori
                reloaded_h, meta_h = load_checkpoint(ckpt_path, device="cpu", half=True)
                self.assertNotIn("state_dict", meta_h)
                self.assertEqual(next(reloaded_h.parameters()).dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
