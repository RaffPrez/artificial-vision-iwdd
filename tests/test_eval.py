"""Unit tests for eval.py matching the examples in artificial-vision-final-project.pdf (pp. 12-13)."""

import json
import os
import tempfile
import unittest

import eval as ev


class TestEvalMetrics(unittest.TestCase):
    def _write_case(self, root: str, stem: str, gt_label: bool, gt_ts: int, pred_text: str | None, event_type: str = "static dumping") -> None:
        labels_dir = os.path.join(root, "labels")
        results_dir = os.path.join(root, "results")
        os.makedirs(labels_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(labels_dir, f"{stem}.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "label": "true" if gt_label else "false",
                    "timestamp": gt_ts,
                    "metadata": {
                        "video_id": f"{stem}.mp4",
                        "event_type": event_type if gt_label else "normal",
                        "time_of_day": "day",
                        "lighting": "high",
                    },
                },
                f,
            )
        if pred_text is not None:
            with open(os.path.join(results_dir, f"{stem}.txt"), "w", encoding="utf-8") as f:
                f.write(pred_text)

    def test_pdf_page12_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # All 7 cases from page 12 with g=12, delta_t=5, t_max=10 (valid: [7, 22])
            self._write_case(tmp, "v1_tp_early", True, 12, "9")     # TP, |9-12|=3
            self._write_case(tmp, "v2_tp_late", True, 12, "20")     # TP, |20-12|=8
            self._write_case(tmp, "v3_mis_early", True, 12, "4")    # FP + FN
            self._write_case(tmp, "v4_mis_late", True, 12, "26")    # FP + FN
            self._write_case(tmp, "v5_missed", True, 12, "")        # FN
            self._write_case(tmp, "v6_false_alarm", False, -1, "8") # FP
            self._write_case(tmp, "v7_tn", False, -1, "")           # TN

            gt = ev.load_ground_truth(os.path.join(tmp, "labels"))
            evals = [ev.evaluate_video(s, d, os.path.join(tmp, "results"), delta_t=5.0, t_max=10.0) for s, d in gt.items()]
            m = ev.compute_metrics(evals, t_max=10.0, m_target=2.0, gpu_gib=3.0)

            self.assertEqual(m["tp"], 2)
            self.assertEqual(m["tn"], 1)
            self.assertEqual(m["fp"], 3)
            self.assertEqual(m["fn"], 3)
            self.assertAlmostEqual(m["precision"], 2 / 5)
            self.assertAlmostEqual(m["recall"], 2 / 5)
            self.assertAlmostEqual(m["f1"], 2 / 5)
            # Mean absolute delay across TPs = (3 + 8) / 2 = 5.5
            self.assertAlmostEqual(m["delay_abs_mean"], 5.5)
            self.assertAlmostEqual(m["d_norm"], 1.0 - 5.5 / 10.0)
            # M_norm = max(0, 3.0 / 2.0 - 1) = 0.5
            self.assertAlmostEqual(m["m_norm"], 0.5)

    def test_boundary_inclusivity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Valid iff g - delta_t <= p <= g + t_max
            self._write_case(tmp, "b_low", True, 12, "7")
            self._write_case(tmp, "b_high", True, 12, "22")
            gt = ev.load_ground_truth(os.path.join(tmp, "labels"))
            evals = [ev.evaluate_video(s, d, os.path.join(tmp, "results"), delta_t=5.0, t_max=10.0) for s, d in gt.items()]
            m = ev.compute_metrics(evals, t_max=10.0, m_target=2.0)
            self.assertEqual(m["tp"], 2)
            self.assertEqual(m["fp"], 0)
            self.assertEqual(m["fn"], 0)


if __name__ == "__main__":
    unittest.main()
