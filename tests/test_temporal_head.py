"""Unit test per CausalTemporalHead, estrazione feature, streaming e loss temporale."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from eval_oof_checks import ScalarCausalCalibrator
from run_temporal_cv import build_video_targets, compute_temporal_loss
from src.dataset import VideoRecord
from src.model import (
    build_action_model,
    extract_features_and_logit,
    get_feature_dim,
    load_checkpoint,
    save_checkpoint,
)
from src.temporal_head import CausalTemporalActionModel, CausalTemporalHead


class TestTemporalHead(unittest.TestCase):
    def test_extract_features_and_logit_matches_forward(self) -> None:
        torch.manual_seed(0)
        for name, sz in (("r2plus1d_18", 112), ("s3d", 224)):
            model = build_action_model(name, pretrained=False, num_classes=1, dropout=0.3)
            model.eval()
            x = torch.randn(2, 3, 16, sz, sz)
            with torch.no_grad():
                expected = model(x)
                feat, got = extract_features_and_logit(model, name, x)
            self.assertEqual(feat.shape, (2, get_feature_dim(model, name)))
            self.assertTrue(torch.allclose(expected, got, atol=1e-5))

    def test_causality_and_step_equivalence(self) -> None:
        torch.manual_seed(1)
        head = CausalTemporalHead(feat_dim=64, proj_dim=16, hidden_dim=16, dropout=0.4)
        # Inizializza out_fc != 0 per testare davvero la dinamica GRU + causalita'
        with torch.no_grad():
            head.out_fc.weight.normal_(0.0, 0.2)
            head.out_fc.bias.fill_(0.1)
        head.eval()

        feats = torch.randn(2, 6, 64)
        base_logits = torch.randn(2, 6, 1)

        with torch.no_grad():
            seq_out = head(feats, base_logits)

            # 1) Verifica causalita' stretta: perturbare chunk >= 3 non cambia 0..2
            feats_mod = feats.clone()
            logits_mod = base_logits.clone()
            feats_mod[:, 3:] += 5.0
            logits_mod[:, 3:] -= 3.0
            seq_mod = head(feats_mod, logits_mod)
            self.assertTrue(torch.allclose(seq_out[:, :3], seq_mod[:, :3], atol=1e-6))

            # 2) Verifica equivalenza esatta forward() vs step() chunk-by-chunk
            state = head.init_state()
            step_outs = []
            for t in range(6):
                y_t, state = head.step(feats[:, t], base_logits[:, t], state)
                step_outs.append(y_t)
            step_seq = torch.stack(step_outs, dim=1)
            self.assertTrue(torch.allclose(seq_out, step_seq, atol=1e-5))

    def test_checkpoint_roundtrip_and_stream_wrapper(self) -> None:
        torch.manual_seed(2)
        backbone = build_action_model("r2plus1d_18", pretrained=False, num_classes=1, dropout=0.3)
        t_cfg = {"feat_dim": 512, "proj_dim": 16, "hidden_dim": 16, "dropout": 0.4}
        head = CausalTemporalHead(**t_cfg)
        with torch.no_grad():
            head.out_fc.weight.normal_(0.0, 0.1)
        wrapper = CausalTemporalActionModel(backbone, "r2plus1d_18", head, t_cfg)
        wrapper.eval()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "temporal_r2p.pt"
            save_checkpoint(ckpt_path, wrapper, model_name="r2plus1d_18", dropout=0.3)
            reloaded, meta = load_checkpoint(ckpt_path, device="cpu")
            self.assertIn("temporal_head_cfg", meta)
            self.assertIsInstance(reloaded, CausalTemporalActionModel)

            x1 = torch.randn(1, 3, 16, 112, 112)
            x2 = torch.randn(1, 3, 16, 112, 112)
            with torch.no_grad():
                wrapper.reset_stream()
                o1_a = wrapper.forward_stream_chunk(x1)
                o2_a = wrapper.forward_stream_chunk(x2)

                reloaded.reset_stream()
                o1_b = reloaded.forward_stream_chunk(x1)
                o2_b = reloaded.forward_stream_chunk(x2)
            self.assertTrue(torch.allclose(o1_a, o1_b, atol=1e-5))
            self.assertTrue(torch.allclose(o2_a, o2_b, atol=1e-5))

    def test_build_targets_and_temporal_loss(self) -> None:
        pos_rec = VideoRecord(
            stem="vid0001", video_path=Path("vid0001.mp4"), is_positive=True,
            onset=10.0, duration=20.0, fps=30.0, event_type="static dumping", time_of_day="day",
        )
        t_starts = [0.0, 3.2, 6.4, 9.6, 12.8, 16.0]
        t_ends = [3.2, 6.4, 9.6, 12.8, 16.0, 19.2]
        targets, weights, early_mask = build_video_targets(pos_rec, t_starts, t_ends)
        # Chunk 0 (end=3.2 -> floor=3 < 5) e' early sicuro; chunk 3 (12.8) & 4 (16.0) sono positivi
        self.assertTrue(bool(early_mask[0]))
        self.assertEqual(float(targets[0]), 0.0)
        self.assertEqual(float(targets[3]), 1.0)
        self.assertEqual(float(targets[4]), 1.0)

        logits = torch.zeros(len(t_ends), 1, requires_grad=True)
        loss = compute_temporal_loss(logits, targets, weights, early_mask, is_positive=True)
        loss.backward()
        self.assertIsNotNone(logits.grad)

        neg_rec = VideoRecord(
            stem="vid0002", video_path=Path("vid0002.mp4"), is_positive=False,
            onset=-1.0, duration=12.0, fps=30.0, event_type="normal", time_of_day="day",
        )
        nt, nw, ne = build_video_targets(neg_rec, t_starts[:3], t_ends[:3])
        self.assertTrue(torch.all(nt == 0.0))
        self.assertTrue(torch.all(nw == 1.0))
        self.assertFalse(bool(ne.any()))

    def test_scalar_causal_calibrator_identity_and_causality(self) -> None:
        torch.manual_seed(3)
        cal = ScalarCausalCalibrator()
        z = torch.randn(6)
        with torch.no_grad():
            out_init = cal(z).reshape(-1)
            self.assertTrue(torch.allclose(out_init, z, atol=1e-6))

            cal.linear.weight.copy_(torch.tensor([[0.8, 0.3, -0.2, 0.15, -0.4]]))
            cal.linear.bias.fill_(-0.1)
            y_orig = cal(z).reshape(-1)

            z_mod = z.clone()
            z_mod[3:] += 4.5
            y_mod = cal(z_mod).reshape(-1)
            self.assertTrue(torch.allclose(y_orig[:3], y_mod[:3], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
