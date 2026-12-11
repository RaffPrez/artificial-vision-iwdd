"""Official evaluation script for MIVIA-IWDD-500 (Artificial Vision Final Project).

Implements the exact counting rules and metrics defined in
artificial-vision-final-project.pdf (pages 12-13, 16).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Any

VALID_INT_RE = re.compile(r"^[+-]?\d+$")


@dataclass(frozen=True)
class VideoEval:
    """Evaluation outcome for a single video."""

    stem: str
    gt_positive: bool
    gt_timestamp: int
    event_type: str
    time_of_day: str
    lighting: str
    pred_timestamp: int | None
    status: str
    tp: int
    tn: int
    fp: int
    fn: int
    abs_delay: float | None
    signed_delay: float | None
    file_missing: bool = False
    file_malformed: bool = False


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate Illegal Waste Dumping Detection predictions against MIVIA-IWDD-500 labels."
    )
    parser.add_argument(
        "--labels",
        type=str,
        required=True,
        help="Directory containing ground-truth .json annotation files (e.g. dataset/val/labels).",
    )
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Directory containing predicted .txt files produced by test.py.",
    )
    parser.add_argument(
        "--videos",
        type=str,
        default=None,
        help="Optional directory of input videos to check completeness against --results.",
    )
    parser.add_argument(
        "--delta-t",
        type=float,
        default=5.0,
        help="Early-margin tolerance in seconds (default: 5.0 per project PDF).",
    )
    parser.add_argument(
        "--t-max",
        type=float,
        default=10.0,
        help="Late-margin tolerance / max notification delay in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--m-target",
        type=float,
        default=2.0,
        help="Target GPU memory budget in GiB (default: 2.0).",
    )
    parser.add_argument(
        "--gpu-gib",
        type=float,
        default=None,
        help="Optional measured peak GPU memory in GiB to compute M_norm.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero code if any .txt file is missing, malformed, or unmatched.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Optional path to save detailed summary and per-video evaluation JSON.",
    )
    return parser.parse_args()


def load_ground_truth(labels_dir: str) -> dict[str, dict[str, Any]]:
    """Load all .json ground-truth files keyed by filename stem."""
    if not os.path.isdir(labels_dir):
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    gt: dict[str, dict[str, Any]] = {}
    for fname in sorted(os.listdir(labels_dir)):
        if not fname.lower().endswith(".json"):
            continue
        stem = os.path.splitext(fname)[0]
        path = os.path.join(labels_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            gt[stem] = json.load(f)
    if not gt:
        raise ValueError(f"No .json annotation files found in: {labels_dir}")
    return gt


def parse_prediction_file(txt_path: str) -> tuple[int | None, bool, bool]:
    """Read a prediction .txt file.

    Returns:
        (pred_timestamp, is_missing, is_malformed)
    """
    if not os.path.isfile(txt_path):
        return None, True, False

    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read().strip()

    if raw == "":
        return None, False, False

    if not VALID_INT_RE.match(raw):
        return None, False, True

    return int(raw), False, False


def evaluate_video(
    stem: str,
    gt_data: dict[str, Any],
    results_dir: str,
    delta_t: float,
    t_max: float,
) -> VideoEval:
    """Evaluate a single video prediction according to the project specification."""
    label_val = gt_data.get("label")
    gt_positive = str(label_val).strip().lower() == "true"
    gt_ts = int(gt_data.get("timestamp", -1))
    md = gt_data.get("metadata", {}) or {}
    event_type = str(md.get("event_type", "unknown"))
    time_of_day = str(md.get("time_of_day", "unknown"))
    lighting = str(md.get("lighting", "unknown"))

    txt_path = os.path.join(results_dir, f"{stem}.txt")
    pred_ts, is_missing, is_malformed = parse_prediction_file(txt_path)

    if gt_positive:
        if pred_ts is None:
            return VideoEval(
                stem=stem,
                gt_positive=True,
                gt_timestamp=gt_ts,
                event_type=event_type,
                time_of_day=time_of_day,
                lighting=lighting,
                pred_timestamp=None,
                status="missed",
                tp=0,
                tn=0,
                fp=0,
                fn=1,
                abs_delay=None,
                signed_delay=None,
                file_missing=is_missing,
                file_malformed=is_malformed,
            )

        if (gt_ts - delta_t) <= pred_ts <= (gt_ts + t_max):
            if pred_ts < gt_ts:
                status = "tp_early"
            elif pred_ts == gt_ts:
                status = "tp_exact"
            else:
                status = "tp_late"
            return VideoEval(
                stem=stem,
                gt_positive=True,
                gt_timestamp=gt_ts,
                event_type=event_type,
                time_of_day=time_of_day,
                lighting=lighting,
                pred_timestamp=pred_ts,
                status=status,
                tp=1,
                tn=0,
                fp=0,
                fn=0,
                abs_delay=float(abs(pred_ts - gt_ts)),
                signed_delay=float(pred_ts - gt_ts),
                file_missing=is_missing,
                file_malformed=is_malformed,
            )

        status = "mislocalized_early" if pred_ts < (gt_ts - delta_t) else "mislocalized_late"
        return VideoEval(
            stem=stem,
            gt_positive=True,
            gt_timestamp=gt_ts,
            event_type=event_type,
            time_of_day=time_of_day,
            lighting=lighting,
            pred_timestamp=pred_ts,
            status=status,
            tp=0,
            tn=0,
            fp=1,
            fn=1,
            abs_delay=None,
            signed_delay=None,
            file_missing=is_missing,
            file_malformed=is_malformed,
        )

    # Negative video
    if pred_ts is None:
        return VideoEval(
            stem=stem,
            gt_positive=False,
            gt_timestamp=gt_ts,
            event_type=event_type,
            time_of_day=time_of_day,
            lighting=lighting,
            pred_timestamp=None,
            status="tn",
            tp=0,
            tn=1,
            fp=0,
            fn=0,
            abs_delay=None,
            signed_delay=None,
            file_missing=is_missing,
            file_malformed=is_malformed,
        )

    return VideoEval(
        stem=stem,
        gt_positive=False,
        gt_timestamp=gt_ts,
        event_type=event_type,
        time_of_day=time_of_day,
        lighting=lighting,
        pred_timestamp=pred_ts,
        status="false_alarm",
        tp=0,
        tn=0,
        fp=1,
        fn=0,
        abs_delay=None,
        signed_delay=None,
        file_missing=is_missing,
        file_malformed=is_malformed,
    )


def compute_metrics(
    items: list[VideoEval],
    t_max: float,
    m_target: float,
    gpu_gib: float | None = None,
) -> dict[str, Any]:
    """Aggregate confusion counts and official metrics over a list of VideoEval."""
    tp = sum(x.tp for x in items)
    tn = sum(x.tn for x in items)
    fp = sum(x.fp for x in items)
    fn = sum(x.fn for x in items)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    abs_delays = [x.abs_delay for x in items if x.abs_delay is not None]
    signed_delays = [x.signed_delay for x in items if x.signed_delay is not None]
    mean_delay = sum(abs_delays) / len(abs_delays) if abs_delays else None
    mean_signed_delay = sum(signed_delays) / len(signed_delays) if signed_delays else None
    d_norm = max(0.0, 1.0 - (mean_delay / t_max)) if (mean_delay is not None and t_max > 0) else 0.0

    m_norm = max(0.0, (gpu_gib / m_target) - 1.0) if (gpu_gib is not None and m_target > 0) else None
    status_counts = dict(Counter(x.status for x in items))

    return {
        "n_videos": len(items),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "delay_abs_mean": mean_delay,
        "delay_signed_mean": mean_signed_delay,
        "d_norm": d_norm,
        "gpu_gib": gpu_gib,
        "m_norm": m_norm,
        "status_counts": status_counts,
    }


def group_breakdown(
    items: list[VideoEval],
    attr: str,
    t_max: float,
    m_target: float,
) -> dict[str, dict[str, Any]]:
    """Compute metrics grouped by a metadata attribute on VideoEval."""
    buckets: dict[str, list[VideoEval]] = {}
    for item in items:
        key = str(getattr(item, attr))
        buckets.setdefault(key, []).append(item)
    return {k: compute_metrics(v, t_max=t_max, m_target=m_target) for k, v in sorted(buckets.items())}


def format_opt(val: float | None, fmt: str = ".4f", suffix: str = "") -> str:
    """Format an optional float metric cleanly."""
    if val is None:
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def print_report(
    summary: dict[str, Any],
    by_event: dict[str, dict[str, Any]],
    by_tod: dict[str, dict[str, Any]],
    by_light: dict[str, dict[str, Any]],
    missing_stems: list[str],
    malformed_stems: list[str],
    extra_results: list[str],
    missing_for_videos: list[str],
    delta_t: float,
    t_max: float,
    m_target: float,
) -> None:
    """Print a human-readable evaluation report."""
    print(f"=== MIVIA-IWDD-500 Evaluation (delta_t={delta_t:g}s, T_max={t_max:g}s, M_target={m_target:g} GiB) ===")
    print(f"Videos evaluated : {summary['n_videos']}")
    print(
        f"Counts           : TP={summary['tp']}  TN={summary['tn']}  "
        f"FP={summary['fp']}  FN={summary['fn']}"
    )
    sc = summary["status_counts"]
    print(
        "Breakdown        : "
        f"tp_early={sc.get('tp_early', 0)}, tp_exact={sc.get('tp_exact', 0)}, tp_late={sc.get('tp_late', 0)}, "
        f"mislocalized_early={sc.get('mislocalized_early', 0)}, mislocalized_late={sc.get('mislocalized_late', 0)}, "
        f"missed={sc.get('missed', 0)}, false_alarm={sc.get('false_alarm', 0)}, tn={sc.get('tn', 0)}"
    )
    print(f"Precision (P)    : {summary['precision']:.4f}")
    print(f"Recall (R)       : {summary['recall']:.4f}")
    print(f"F1-score         : {summary['f1']:.4f}  <-- primary ranking metric")
    print(
        f"Delay (D)        : {format_opt(summary['delay_abs_mean'], '.3f', ' s')} "
        f"(signed mean: {format_opt(summary['delay_signed_mean'], '+.3f', ' s')}) | "
        f"D_norm={summary['d_norm']:.4f}"
    )
    if summary["gpu_gib"] is not None:
        print(f"GPU Memory (M)   : {summary['gpu_gib']:.3f} GiB | M_norm={summary['m_norm']:.4f}")

    print("\n--- By event_type ---")
    for k, m in by_event.items():
        print(
            f"  {k:<16} n={m['n_videos']:<3} TP={m['tp']:<3} TN={m['tn']:<3} FP={m['fp']:<3} FN={m['fn']:<3} "
            f"R={m['recall']:.3f}  D={format_opt(m['delay_abs_mean'], '.2f', 's')}"
        )

    print("\n--- By time_of_day ---")
    for k, m in by_tod.items():
        print(
            f"  {k:<16} n={m['n_videos']:<3} P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f} D={format_opt(m['delay_abs_mean'], '.2f', 's')}"
        )

    print("\n--- By lighting ---")
    for k, m in by_light.items():
        print(
            f"  {k:<16} n={m['n_videos']:<3} P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f} D={format_opt(m['delay_abs_mean'], '.2f', 's')}"
        )

    if missing_stems or malformed_stems or extra_results or missing_for_videos:
        print("\n--- Format / Completeness Warnings ---")
        if missing_stems:
            print(f"  Missing .txt for {len(missing_stems)} labeled videos (first 10): {missing_stems[:10]}")
        if malformed_stems:
            print(f"  Malformed .txt in {len(malformed_stems)} files (first 10): {malformed_stems[:10]}")
        if extra_results:
            print(f"  Extra .txt without matching label ({len(extra_results)}): {extra_results[:10]}")
        if missing_for_videos:
            print(f"  Missing .txt for videos in --videos ({len(missing_for_videos)}): {missing_for_videos[:10]}")


def main() -> int:
    """Entry point."""
    args = parse_args()
    if not os.path.isdir(args.results):
        print(f"ERROR: Results directory not found: {args.results}", file=sys.stderr)
        return 2

    gt = load_ground_truth(args.labels)
    evals = [
        evaluate_video(stem, gt_data, args.results, args.delta_t, args.t_max)
        for stem, gt_data in gt.items()
    ]

    summary = compute_metrics(evals, t_max=args.t_max, m_target=args.m_target, gpu_gib=args.gpu_gib)
    by_event = group_breakdown(evals, "event_type", t_max=args.t_max, m_target=args.m_target)
    by_tod = group_breakdown(evals, "time_of_day", t_max=args.t_max, m_target=args.m_target)
    by_light = group_breakdown(evals, "lighting", t_max=args.t_max, m_target=args.m_target)

    result_stems = {
        os.path.splitext(f)[0]
        for f in os.listdir(args.results)
        if f.lower().endswith(".txt")
    }
    missing_stems = [x.stem for x in evals if x.file_missing]
    malformed_stems = [x.stem for x in evals if x.file_malformed]
    extra_results = sorted(result_stems - set(gt.keys()))

    missing_for_videos: list[str] = []
    if args.videos is not None:
        if not os.path.isdir(args.videos):
            print(f"ERROR: Videos directory not found: {args.videos}", file=sys.stderr)
            return 2
        video_stems = {
            os.path.splitext(f)[0]
            for f in os.listdir(args.videos)
            if os.path.splitext(f)[1].lower() in {".mp4", ".avi", ".mov", ".mkv"}
        }
        missing_for_videos = sorted(video_stems - result_stems)

    print_report(
        summary=summary,
        by_event=by_event,
        by_tod=by_tod,
        by_light=by_light,
        missing_stems=missing_stems,
        malformed_stems=malformed_stems,
        extra_results=extra_results,
        missing_for_videos=missing_for_videos,
        delta_t=args.delta_t,
        t_max=args.t_max,
        m_target=args.m_target,
    )

    if args.save_json:
        out_dir = os.path.dirname(os.path.abspath(args.save_json))
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            "config": {
                "delta_t": args.delta_t,
                "t_max": args.t_max,
                "m_target": args.m_target,
            },
            "summary": summary,
            "by_event_type": by_event,
            "by_time_of_day": by_tod,
            "by_lighting": by_light,
            "warnings": {
                "missing_stems": missing_stems,
                "malformed_stems": malformed_stems,
                "extra_results": extra_results,
                "missing_for_videos": missing_for_videos,
            },
            "per_video": [x.__dict__ for x in evals],
        }
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved JSON report to: {args.save_json}")

    if args.strict and (missing_stems or malformed_stems or extra_results or missing_for_videos):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
