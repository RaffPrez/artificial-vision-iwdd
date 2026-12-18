"""Unit tests per VideoMAEActionModel, registry e checkpoint offline."""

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
    """Costruisce un finto modulo transformers per testare senza rete/pacchetto."""
    mod = types.ModuleType("transformers")

    class FakeVideoMAEConfig:
        def __init__(self, **kwargs) -> None:
            self.hidden_size = int(kwargs.get("hidden_size", 32))
            self.num_hidden_layers = int(kwargs.get("num_hidden_layers", 6))
            self.layer_norm_eps = float(kwargs.get("layer_norm_eps", 1e-12))
            self.use_mean_pooling = bool(kwargs.get("use_mean_pooling", True))
            self._data = dict(kwargs)
            self._data.setdefault("hidden_size", self.hidden_size)
            self._data.setdefault("num_hidden_layers", self.num_hidden_layers)
            self._data.setdefault("layer_norm_eps", self.layer_norm_eps)
            self._data.setdefault("use_mean_pooling", self.use_mean_pooling)

        @classmethod
        def from_dict(cls, cfg_dict: dict) -> "FakeVideoMAEConfig":
            return cls(**cfg_dict)

        def to_dict(self) -> dict:
            return dict(self._data)

    class FakeEncoder(nn.Module):
        def __init__(self, hidden_size: int, n_layers: int) -> None:
            super().__init__()
            self.layer = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(n_layers)])

    class FakeOutput:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    class FakeVideoMAEModel(nn.Module):
        def __init__(self, config: FakeVideoMAEConfig) -> None:
            super().__init__()
            self.config = config
            self.embeddings = nn.Linear(3, config.hidden_size)
            self.encoder = FakeEncoder(config.hidden_size, config.num_hidden_layers)
            self.layernorm = nn.LayerNorm(config.hidden_size)
            self.grad_ckpt_enabled = False
            self.grad_ckpt_kwargs: dict | None = None

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
            self.grad_ckpt_enabled = True
            self.grad_ckpt_kwargs = gradient_checkpointing_kwargs

        def gradient_checkpointing_disable(self) -> None:
            self.grad_ckpt_enabled = False

        def forward(self, pixel_values: torch.Tensor) -> FakeOutput:
            # pixel_values ha shape (B, T, C, H, W)
            assert pixel_values.ndim == 5 and pixel_values.shape[2] == 3
            pooled_spatial = pixel_values.mean(dim=(3, 4))  # (B, T, 3)
            h = self.embeddings(pooled_spatial)  # (B, T, H)
            for blk in self.encoder.layer:
                h = torch.relu(blk(h))
            return FakeOutput(self.layernorm(h))

    class FakeVideoMAEForVideoClassification(nn.Module):
        def __init__(self, config: FakeVideoMAEConfig) -> None:
            super().__init__()
            self.videomae = FakeVideoMAEModel(config)
            self.fc_norm = nn.LayerNorm(config.hidden_size) if config.use_mean_pooling else None

        @classmethod
        def from_pretrained(cls, repo: str) -> "FakeVideoMAEForVideoClassification":
            cfg = FakeVideoMAEConfig(hidden_size=32, num_hidden_layers=6, use_mean_pooling=True)
            out = cls(cfg)
            out.loaded_repo = repo
            return out

    mod.VideoMAEConfig = FakeVideoMAEConfig
    mod.VideoMAEModel = FakeVideoMAEModel
    mod.VideoMAEForVideoClassification = FakeVideoMAEForVideoClassification
    return mod


class TestVideoMAESupport(unittest.TestCase):
    def test_registry_specs(self) -> None:
        from src.model import IMAGENET_MEAN, IMAGENET_STD, MODEL_REGISTRY

        self.assertIn("videomae_large_k400", MODEL_REGISTRY)
        self.assertIn("videomae_base_ssv2", MODEL_REGISTRY)
        for name, expected_repo in [
            ("videomae_large_k400", "MCG-NJU/videomae-large-finetuned-kinetics"),
            ("videomae_base_ssv2", "MCG-NJU/videomae-base-finetuned-ssv2"),
        ]:
            spec = MODEL_REGISTRY[name]
            self.assertEqual(spec.family, "videomae")
            self.assertEqual(spec.img_size, 224)
            self.assertEqual(spec.head_attr, "head")
            self.assertEqual(spec.mean, IMAGENET_MEAN)
            self.assertEqual(spec.std, IMAGENET_STD)
            self.assertEqual(spec.hf_repo, expected_repo)

    def test_stages_grad_checkpointing_param_groups_and_offline_roundtrip(self) -> None:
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
            model = build_action_model(
                name="videomae_large_k400",
                pretrained=True,
                num_classes=1,
                dropout=0.2,
            )
            self.assertEqual(get_feature_dim(model, "videomae_large_k400"), 32)

            # Stage A: head + fc_norm addestrabili, encoder congelato ed eval(), grad ckpt off
            set_trainable_stage(model, "videomae_large_k400", "head")
            model.train(True)
            self.assertFalse(model.videomae.training)
            self.assertTrue(model.fc_norm.training)
            self.assertTrue(model.head.training)
            self.assertFalse(model.videomae.grad_ckpt_enabled)
            self.assertFalse(any(p.requires_grad for p in model.videomae.parameters()))
            self.assertTrue(all(p.requires_grad for p in model.fc_norm.parameters()))
            self.assertTrue(all(p.requires_grad for p in model.head.parameters()))

            x = torch.randn(2, 3, 16, 24, 24)
            loss_a = model(x).sum()
            loss_a.backward()
            self.assertTrue(all(p.grad is None for p in model.videomae.parameters()))
            self.assertTrue(all(p.grad is not None for p in model.head.parameters()))
            model.zero_grad(set_to_none=True)

            # Stage B: ultimi 4 blocchi + layernorm + fc_norm + head, grad ckpt non-reentrant
            set_trainable_stage(model, "videomae_large_k400", "partial")
            model.train(True)
            self.assertTrue(model.videomae.grad_ckpt_enabled)
            self.assertEqual(model.videomae.grad_ckpt_kwargs, {"use_reentrant": False})
            self.assertFalse(model.videomae.embeddings.training)
            self.assertFalse(model.videomae.encoder.layer[0].training)
            self.assertFalse(model.videomae.encoder.layer[1].training)
            for idx in range(2, 6):
                self.assertTrue(model.videomae.encoder.layer[idx].training)
            self.assertTrue(all(p.requires_grad for p in model.videomae.layernorm.parameters()))

            # Differenziamento LR head (fc_norm + head) vs backbone
            groups = get_optimizer_param_groups(
                model, "videomae_large_k400", backbone_lr=1.5e-5, head_lr=2e-4, weight_decay=0.05
            )
            head_lrs = {g["lr"] for g in groups if any(p is model.fc_norm.weight for p in g["params"])}
            self.assertEqual(head_lrs, {2e-4})

            loss_b = model(x).sum()
            loss_b.backward()
            self.assertIsNone(model.videomae.encoder.layer[0].weight.grad)
            self.assertIsNotNone(model.videomae.encoder.layer[5].weight.grad)

            # Extract features + roundtrip offline (no pretrained download!)
            model.eval()
            with torch.inference_mode():
                feat, logit = extract_features_and_logit(model, "videomae_large_k400", x)
                direct = model(x)
            self.assertEqual(tuple(feat.shape), (2, 32))
            self.assertTrue(torch.allclose(logit, direct, atol=1e-6))

            with tempfile.TemporaryDirectory() as tmp:
                ckpt_path = Path(tmp) / "videomae_test.pt"
                save_checkpoint(ckpt_path, model, model_name="videomae_large_k400", dropout=0.2)

                def _forbid_download(*_a, **_kw):
                    raise AssertionError("load_checkpoint non deve mai chiamare from_pretrained!")

                fake_tf.VideoMAEForVideoClassification.from_pretrained = classmethod(_forbid_download)
                reloaded, meta = load_checkpoint(ckpt_path, device="cpu")
                self.assertIn("hf_config", meta)
                with torch.inference_mode():
                    out_reload = reloaded(x)
                self.assertTrue(torch.allclose(direct, out_reload, atol=1e-6))

    def test_unfreeze_blocks_llrd_and_warmup_scheduler(self) -> None:
        from src.model import build_action_model, get_optimizer_param_groups, set_trainable_stage
        from train import build_stage_b_scheduler

        fake_tf = _make_fake_transformers_module()
        with patch.dict(sys.modules, {"transformers": fake_tf}):
            model = build_action_model(
                name="videomae_base_ssv2", pretrained=True, num_classes=1, dropout=0.2
            )
            set_trainable_stage(model, "videomae_base_ssv2", "partial", unfreeze_blocks=5)
            self.assertFalse(any(p.requires_grad for p in model.videomae.encoder.layer[0].parameters()))
            for idx in range(1, 6):
                self.assertTrue(all(p.requires_grad for p in model.videomae.encoder.layer[idx].parameters()))

            groups = get_optimizer_param_groups(
                model,
                "videomae_base_ssv2",
                backbone_lr=4e-5,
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
            self.assertAlmostEqual(_lr_for(model.fc_norm.weight), 2e-4, places=10)
            for idx in range(1, 6):
                depth = 5 - idx
                self.assertAlmostEqual(
                    _lr_for(model.videomae.encoder.layer[idx].weight),
                    4e-5 * (0.75 ** depth),
                    places=10,
                )

            opt = torch.optim.AdamW(groups)
            sched = build_stage_b_scheduler(opt, epochs_ft=10, warmup_epochs=2)
            lrs_head = [opt.param_groups[0]["lr"]]
            for _ in range(10):
                opt.step()
                sched.step()
                lrs_head.append(opt.param_groups[0]["lr"])
            # Cresce durante le prime 2 epoche di warmup, poi scende col cosine
            self.assertLess(lrs_head[0], lrs_head[1])
            self.assertLess(lrs_head[1], lrs_head[2])
            self.assertGreater(lrs_head[2], lrs_head[-1])


if __name__ == "__main__":
    unittest.main()
