"""Unit tests per TimesformerActionModel (TimeSformer-HR SSv2), registry, LLRD e checkpoint offline."""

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
    """Costruisce un finto modulo transformers per testare TimeSformer senza rete/pacchetto."""
    mod = types.ModuleType("transformers")

    class FakeTimesformerConfig:
        def __init__(self, **kwargs) -> None:
            self.image_size = int(kwargs.get("image_size", 448))
            self.patch_size = int(kwargs.get("patch_size", 16))
            self.num_channels = int(kwargs.get("num_channels", 3))
            self.num_frames = int(kwargs.get("num_frames", 16))
            self.hidden_size = int(kwargs.get("hidden_size", 32))
            self.num_hidden_layers = int(kwargs.get("num_hidden_layers", 6))
            self.num_attention_heads = int(kwargs.get("num_attention_heads", 4))
            self.intermediate_size = int(kwargs.get("intermediate_size", 64))
            self.attention_type = str(kwargs.get("attention_type", "divided_space_time"))
            self.num_labels = int(kwargs.get("num_labels", 174))
            self._data = dict(kwargs)
            self._data.setdefault("image_size", self.image_size)
            self._data.setdefault("patch_size", self.patch_size)
            self._data.setdefault("num_channels", self.num_channels)
            self._data.setdefault("num_frames", self.num_frames)
            self._data.setdefault("hidden_size", self.hidden_size)
            self._data.setdefault("num_hidden_layers", self.num_hidden_layers)
            self._data.setdefault("num_attention_heads", self.num_attention_heads)
            self._data.setdefault("intermediate_size", self.intermediate_size)
            self._data.setdefault("attention_type", self.attention_type)
            self._data.setdefault("num_labels", self.num_labels)

        @classmethod
        def from_dict(cls, cfg_dict: dict) -> "FakeTimesformerConfig":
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

    class FakeTimesformerModel(nn.Module):
        def __init__(self, config: FakeTimesformerConfig) -> None:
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
            assert pixel_values.ndim == 5 and pixel_values.shape[2] == 3
            pooled_spatial = pixel_values.mean(dim=(3, 4))  # (B, T, 3)
            h = self.embeddings(pooled_spatial)
            # Prepend un finto token [CLS] distinguibile dalla media
            cls_tok = h[:, :1, :] * 1.5 + 0.25
            seq = torch.cat([cls_tok, h], dim=1)
            for blk in self.encoder.layer:
                seq = torch.relu(blk(seq))
            return FakeOutput(self.layernorm(seq))

    class FakeTimesformerForVideoClassification(nn.Module):
        def __init__(self, config: FakeTimesformerConfig) -> None:
            super().__init__()
            self.config = config
            self.timesformer = FakeTimesformerModel(config)
            self.classifier = nn.Linear(config.hidden_size, config.num_labels)

        @classmethod
        def from_pretrained(cls, repo: str) -> "FakeTimesformerForVideoClassification":
            cfg = FakeTimesformerConfig(hidden_size=32, num_hidden_layers=6, num_labels=174)
            out = cls(cfg)
            out.loaded_repo = repo
            return out

    mod.TimesformerConfig = FakeTimesformerConfig
    mod.TimesformerModel = FakeTimesformerModel
    mod.TimesformerForVideoClassification = FakeTimesformerForVideoClassification
    return mod


class TestTimesformerSupport(unittest.TestCase):
    def test_registry_spec(self) -> None:
        from src.model import MODEL_REGISTRY, MVIT_MEAN, MVIT_STD

        self.assertIn("timesformer_hr_ssv2", MODEL_REGISTRY)
        spec = MODEL_REGISTRY["timesformer_hr_ssv2"]
        self.assertEqual(spec.family, "timesformer")
        self.assertEqual(spec.img_size, 448)
        self.assertEqual(spec.head_attr, "head")
        self.assertEqual(spec.mean, MVIT_MEAN)
        self.assertEqual(spec.std, MVIT_STD)
        self.assertEqual(spec.hf_repo, "facebook/timesformer-hr-finetuned-ssv2")

    def test_forward_shapes_cls_token_and_feature_extraction(self) -> None:
        from src.model import build_action_model, extract_features_and_logit, get_feature_dim

        fake_tf = _make_fake_transformers_module()
        with patch.dict(sys.modules, {"transformers": fake_tf}):
            torch.manual_seed(0)
            model_bin = build_action_model("timesformer_hr_ssv2", pretrained=True, num_classes=1, dropout=0.2)
            model_3c = build_action_model("timesformer_hr_ssv2", pretrained=True, num_classes=3, dropout=0.2)
            self.assertEqual(get_feature_dim(model_bin, "timesformer_hr_ssv2"), 32)

            x = torch.randn(2, 3, 16, 24, 24)
            model_bin.eval()
            model_3c.eval()
            with torch.inference_mode():
                out_bin = model_bin(x)
                out_3c = model_3c(x)
                feat, logit = extract_features_and_logit(model_bin, "timesformer_hr_ssv2", x)
                seq_out = model_bin.timesformer(pixel_values=x.permute(0, 2, 1, 3, 4).contiguous()).last_hidden_state

            self.assertEqual(tuple(out_bin.shape), (2, 1))
            self.assertEqual(tuple(out_3c.shape), (2, 3))
            self.assertEqual(tuple(feat.shape), (2, 32))
            self.assertTrue(torch.allclose(feat, seq_out[:, 0], atol=1e-6))
            self.assertTrue(torch.allclose(logit, out_bin, atol=1e-6))

    def test_stages_and_grad_checkpointing(self) -> None:
        from src.model import build_action_model, set_trainable_stage

        fake_tf = _make_fake_transformers_module()
        with patch.dict(sys.modules, {"transformers": fake_tf}):
            model = build_action_model("timesformer_hr_ssv2", pretrained=True, num_classes=1, dropout=0.2)
            x = torch.randn(2, 3, 16, 24, 24)

            set_trainable_stage(model, "timesformer_hr_ssv2", "head")
            model.train(True)
            self.assertFalse(model.timesformer.training)
            self.assertFalse(model.timesformer.embeddings.training)
            self.assertTrue(model.head.training)
            self.assertFalse(model.timesformer.grad_ckpt_enabled)
            self.assertFalse(any(p.requires_grad for p in model.timesformer.parameters()))
            self.assertTrue(all(p.requires_grad for p in model.head.parameters()))

            set_trainable_stage(model, "timesformer_hr_ssv2", "partial", unfreeze_blocks=3)
            model.train(True)
            self.assertTrue(model.timesformer.grad_ckpt_enabled)
            self.assertEqual(model.timesformer.grad_ckpt_kwargs, {"use_reentrant": False})
            self.assertFalse(model.timesformer.embeddings.training)
            for idx in (0, 1, 2):
                self.assertFalse(model.timesformer.encoder.layer[idx].training)
            for idx in (3, 4, 5):
                self.assertTrue(model.timesformer.encoder.layer[idx].training)
            self.assertTrue(all(p.requires_grad for p in model.timesformer.layernorm.parameters()))

            model(x).sum().backward()
            self.assertIsNone(model.timesformer.encoder.layer[2].weight.grad)
            self.assertIsNotNone(model.timesformer.encoder.layer[3].weight.grad)
            self.assertIsNotNone(model.timesformer.encoder.layer[5].weight.grad)
            self.assertIsNotNone(model.timesformer.layernorm.weight.grad)

    def test_llrd_param_groups_and_offline_checkpoint_roundtrip(self) -> None:
        from src.model import (
            build_action_model,
            get_optimizer_param_groups,
            load_checkpoint,
            save_checkpoint,
            set_trainable_stage,
        )

        fake_tf = _make_fake_transformers_module()
        with patch.dict(sys.modules, {"transformers": fake_tf}):
            torch.manual_seed(2)
            model = build_action_model("timesformer_hr_ssv2", pretrained=True, num_classes=1, dropout=0.2)
            set_trainable_stage(model, "timesformer_hr_ssv2", "partial", unfreeze_blocks=3)

            groups = get_optimizer_param_groups(
                model,
                "timesformer_hr_ssv2",
                backbone_lr=4e-5,
                head_lr=2e-4,
                weight_decay=0.05,
                layer_decay=0.75,
            )

            def _group_for(param: nn.Parameter) -> dict:
                for g in groups:
                    if any(p is param for p in g["params"]):
                        return g
                raise AssertionError("Parametro mancante dai param_groups.")

            self.assertAlmostEqual(_group_for(model.head[1].weight)["lr"], 2e-4, places=10)
            self.assertAlmostEqual(_group_for(model.timesformer.layernorm.weight)["lr"], 4e-5, places=10)
            self.assertEqual(_group_for(model.timesformer.layernorm.weight)["weight_decay"], 0.0)
            self.assertEqual(_group_for(model.head[1].bias)["weight_decay"], 0.0)

            lr5 = _group_for(model.timesformer.encoder.layer[5].weight)["lr"]
            lr4 = _group_for(model.timesformer.encoder.layer[4].weight)["lr"]
            lr3 = _group_for(model.timesformer.encoder.layer[3].weight)["lr"]
            self.assertAlmostEqual(lr5, 4e-5, places=10)
            self.assertAlmostEqual(lr4, 4e-5 * 0.75, places=10)
            self.assertAlmostEqual(lr3, 4e-5 * (0.75 ** 2), places=10)
            self.assertGreater(lr5, lr4)
            self.assertGreater(lr4, lr3)

            x = torch.randn(2, 3, 16, 24, 24)
            model.eval()
            with torch.inference_mode():
                direct = model(x)

            with tempfile.TemporaryDirectory() as tmp:
                ckpt_path = Path(tmp) / "timesformer_test.pt"
                save_checkpoint(ckpt_path, model, model_name="timesformer_hr_ssv2", dropout=0.2)

                def _forbid_download(*_a, **_kw):
                    raise AssertionError("load_checkpoint non deve mai chiamare from_pretrained!")

                fake_tf.TimesformerForVideoClassification.from_pretrained = classmethod(_forbid_download)
                reloaded, meta = load_checkpoint(ckpt_path, device="cpu")
                self.assertIn("hf_config", meta)
                self.assertNotIn("state_dict", meta)
                with torch.inference_mode():
                    out_reload = reloaded(x)
                self.assertTrue(torch.allclose(direct, out_reload, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
