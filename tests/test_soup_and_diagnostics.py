"""Unit tests per Model Soup, temperature scaling, diagnostica OOF, BG-change e target_fps."""

from __future__ import annotations

import argparse
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torch.nn as nn

from build_model_soup import average_state_dicts, build_soup_checkpoint
from eval_oof_diagnostics import (
    analyze_e19_errors,
    blend_three,
    compute_chunk_bg_change,
    make_initial_bg_ref,
)
from src.dataset import VideoRecord, _build_clip_samples, _sample_t_start
from src.model import build_action_model, load_checkpoint, save_checkpoint
from test import (
    CHAMPION_E19_WEIGHTS,
    _apply_temperature,
    analyze_video_streaming,
    resolve_action_weights_list,
    resolve_default_inference_config,
)
from src.postprocess import OnlineDumpingPostprocessor


class TestSoupAndDiagnostics(unittest.TestCase):
    def test_average_state_dicts_and_validation(self) -> None:
        sd1 = {
            "w": torch.tensor([1.0, 3.0], dtype=torch.float32),
            "n": torch.tensor(10, dtype=torch.int64),
        }
        sd2 = {
            "w": torch.tensor([5.0, 7.0], dtype=torch.float32),
            "n": torch.tensor(20, dtype=torch.int64),
        }
        avg = average_state_dicts([sd1, sd2], weights=[0.25, 0.75])
        self.assertEqual(avg["w"].dtype, torch.float32)
        self.assertTrue(torch.allclose(avg["w"], torch.tensor([4.0, 6.0]), atol=1e-6))
        self.assertEqual(int(avg["n"].item()), 18)  # round(0.25*10 + 0.75*20 = 17.5 -> 18)

        with self.assertRaises(ValueError):
            average_state_dicts([{"a": torch.ones(2)}, {"b": torch.ones(2)}])
        with self.assertRaises(ValueError):
            average_state_dicts([{"a": torch.ones(2)}, {"a": torch.ones(3)}])
        with self.assertRaises(ValueError):
            average_state_dicts([sd1, sd2], weights=[1.0])

    def test_build_soup_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(0)
        m1 = build_action_model("r2plus1d_18", pretrained=False, num_classes=1, dropout=0.2)
        m2 = build_action_model("r2plus1d_18", pretrained=False, num_classes=1, dropout=0.2)
        with torch.no_grad():
            for p1, p2 in zip(m1.parameters(), m2.parameters()):
                p2.copy_(p1 + 0.4)

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "m1.pt"
            p2 = Path(tmp) / "m2.pt"
            out = Path(tmp) / "soup.pt"
            save_checkpoint(p1, m1, model_name="r2plus1d_18", dropout=0.2)
            save_checkpoint(p2, m2, model_name="r2plus1d_18", dropout=0.2)
            build_soup_checkpoint([p1, p2], out, weights=[0.5, 0.5])

            reloaded, meta = load_checkpoint(out, device="cpu")
            self.assertIn("soup_sources", meta["extra"])
            self.assertEqual(len(meta["extra"]["soup_sources"]), 2)
            w_ref = next(iter(m1.parameters()))
            w_soup = next(iter(reloaded.parameters()))
            self.assertTrue(torch.allclose(w_soup, w_ref + 0.2, atol=1e-5))

    def test_temperature_scaling_and_streaming(self) -> None:
        self.assertAlmostEqual(_apply_temperature(0.73, 1.0), 0.73, places=7)
        self.assertGreater(_apply_temperature(0.70, 0.5), 0.70)  # T < 1 sharpens
        self.assertLess(_apply_temperature(0.30, 0.5), 0.30)
        self.assertLess(_apply_temperature(0.70, 2.0), 0.70)  # T > 1 softens
        self.assertGreater(_apply_temperature(0.30, 2.0), 0.30)

        with tempfile.TemporaryDirectory() as tmp:
            vp = Path(tmp) / "vid.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            wr = cv2.VideoWriter(str(vp), fourcc, 5.0, (32, 32))
            for _ in range(20):
                wr.write(np.full((32, 32, 3), 120, dtype=np.uint8))
            wr.release()

            pp = OnlineDumpingPostprocessor(threshold=0.5, persistence_k=1, smooth_prev=False)
            dummy_m = nn.Linear(1, 1)
            meta = {"config": {"clip_len": 16, "target_fps": 5.0, "img_size": 16, "stride_sec": 3.2}}
            onset, decs = analyze_video_streaming(
                video_path=vp,
                model=dummy_m,
                meta=meta,
                device=torch.device("cpu"),
                postprocessor=pp,
                chunk_predictor=lambda *_a, **_kw: 0.75,
                model_temps=[0.8],
            )
            self.assertIsNotNone(onset)
            self.assertGreater(decs[0].raw_prob, 0.75)

    def test_bg_change_invariance_and_object_detection(self) -> None:
        base = np.full((64, 64, 3), 180, dtype=np.uint8)
        cv2.rectangle(base, (5, 5), (25, 25), (120, 120, 120), -1)
        ref = make_initial_bg_ref([base, base, base])

        # Stessa scena piu' scura (shift globale uniforme): diff quasi zero
        dimmed = np.clip(base.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
        md_dim, p95_dim = compute_chunk_bg_change([dimmed, dimmed, dimmed], ref)

        # Nuova sagoma/sacchetto scuro localizzato
        with_obj = base.copy()
        cv2.rectangle(with_obj, (34, 34), (54, 54), (20, 20, 20), -1)
        md_obj, p95_obj = compute_chunk_bg_change([with_obj, with_obj, with_obj], ref)

        self.assertLess(p95_dim, 0.15)
        self.assertGreater(p95_obj, p95_dim + 0.5)
        self.assertGreater(md_obj, md_dim)

    def test_blend_three_and_analyze_e19_errors(self) -> None:
        vj = {
            "v_tp": [(0.0, 3.2, 0.1), (3.2, 6.4, 0.8)],
            "v_fa": [(0.0, 3.2, 0.9), (3.2, 6.4, 0.1)],
            "v_ea": [(0.0, 3.2, 0.8), (3.2, 6.4, 0.1), (6.4, 9.6, 0.1), (9.6, 12.8, 0.1)],
            "v_ms": [(0.0, 3.2, 0.2), (3.2, 6.4, 0.6)],
        }
        vm = {
            "v_tp": [(0.0, 3.2, 0.1), (3.2, 6.4, 0.7)],
            "v_fa": [(0.0, 3.2, 0.2), (3.2, 6.4, 0.1)],
            "v_ea": [(0.0, 3.2, 0.6), (3.2, 6.4, 0.1), (6.4, 9.6, 0.1), (9.6, 12.8, 0.1)],
            "v_ms": [(0.0, 3.2, 0.1), (3.2, 6.4, 0.3)],
        }
        r2 = {k: [(t0, t1, 0.5) for t0, t1, _ in v] for k, v in vj.items()}
        bl = blend_three(vj, vm, r2, 0.5, 0.3, 0.2)
        self.assertAlmostEqual(bl["v_tp"][1][2], 0.5 * 0.8 + 0.3 * 0.7 + 0.2 * 0.5, places=6)

        gt = {
            "v_tp": {"label": "true", "timestamp": 5, "metadata": {"event_type": "static dumping", "time_of_day": "day", "duration": 10.0}},
            "v_fa": {"label": "false", "timestamp": -1, "metadata": {"event_type": "normal", "time_of_day": "day", "duration": 10.0}},
            "v_ea": {"label": "true", "timestamp": 12, "metadata": {"event_type": "dynamic dumping", "time_of_day": "night", "duration": 20.0}},
            "v_ms": {"label": "true", "timestamp": 6, "metadata": {"event_type": "static dumping", "time_of_day": "day", "duration": 30.0}},
        }
        rep = analyze_e19_errors(vj, vm, gt, threshold=0.50)
        self.assertEqual(rep["n_videos"], 4)
        self.assertEqual(rep["fa_agreement"], {"vj_pushed": 1})
        self.assertEqual(rep["early_agreement"], {"both": 1})
        self.assertEqual(rep["missed_caught_by_individual"], {"vj_only_tp": 1})
        self.assertEqual(rep["missed_max_prob_bins"], {"0.40-0.50": 1})

    def test_target_fps_clip_sec_and_hard_neg(self) -> None:
        clip_sec_3fps = 16.0 / 3.0
        rec_short = VideoRecord("short", Path("short.mp4"), True, onset=4.5, duration=15.0, fps=30.0, event_type="static dumping", time_of_day="day")
        rec_long = VideoRecord("long", Path("long.mp4"), True, onset=10.0, duration=20.0, fps=30.0, event_type="static dumping", time_of_day="day")

        samples_short = _build_clip_samples([rec_short], is_train=True, clip_sec=clip_sec_3fps)
        self.assertFalse(any(s.kind == "hard_neg" for s in samples_short))

        samples_long = _build_clip_samples([rec_long], is_train=True, clip_sec=clip_sec_3fps)
        hns = [s for s in samples_long if s.kind == "hard_neg"]
        self.assertEqual(len(hns), 1)
        rng = random.Random(42)
        for _ in range(20):
            t0 = _sample_t_start(hns[0], deterministic=False, rng=rng, clip_sec=clip_sec_3fps)
            self.assertLessEqual(t0 + clip_sec_3fps, 9.5 + 1e-6)

        self.assertEqual(f"{5.0:g}", "5")
        self.assertEqual(f"{3.0:g}", "3")

    def test_default_champion_e19_resolution(self) -> None:
        import config

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            p_vj = wdir / CHAMPION_E19_WEIGHTS[0]
            p_vm = wdir / CHAMPION_E19_WEIGHTS[1]
            p_vj.write_bytes(b"vj")
            p_vm.write_bytes(b"vm")

            with patch.object(config, "WEIGHTS_DIR", wdir):
                resolved = resolve_action_weights_list(None)
                self.assertEqual([p.name for p in resolved], list(CHAMPION_E19_WEIGHTS))

            args_def = argparse.Namespace(
                weights=None, tta_zoom_weight=None, tta_zoom_only_first=False, fp16=False, no_fp16=False
            )
            self.assertEqual(resolve_default_inference_config(args_def, resolved), (0.25, True, True))

            args_nofp16 = argparse.Namespace(
                weights=None, tta_zoom_weight=None, tta_zoom_only_first=False, fp16=False, no_fp16=True
            )
            self.assertEqual(resolve_default_inference_config(args_nofp16, resolved), (0.25, True, False))

            args_exp = argparse.Namespace(
                weights=[str(p_vj)], tta_zoom_weight=None, tta_zoom_only_first=False, fp16=False, no_fp16=False
            )
            self.assertEqual(resolve_default_inference_config(args_exp, [p_vj]), (0.0, False, False))

            args_exp_ovr = argparse.Namespace(
                weights=[str(p_vj)], tta_zoom_weight=0.35, tta_zoom_only_first=False, fp16=True, no_fp16=False
            )
            self.assertEqual(resolve_default_inference_config(args_exp_ovr, [p_vj]), (0.35, False, True))


if __name__ == "__main__":
    unittest.main()
