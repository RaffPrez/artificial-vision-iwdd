"""Fusione causale YOLO-Waste + Background Modeling + Action Model.

Modalita' 1 (CV OOF su dataset/train/, val/ intoccato):
    python -u eval_waste_fusion.py \
      --action-cv-dir results_cv/videomae_base_ssv2_v3 \
      --yolo-waste weights/yolo_waste.pt

Modalita' 2 (Debug visuale su singolo video con box reali sull'immondizia):
    python -u eval_waste_fusion.py \
      --video dataset/val/videos/vid0084.mp4 \
      --action-weights weights/videomae_base_ssv2_full.pt \
      --yolo-waste weights/yolo_waste.pt \
      --out-dir results_debug
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

import config
import eval as ev
from eval_oof_pair import load_oof_json_chunks
from run_cv import _metrics, _row, bootstrap_f1_ci, evaluate_pooled
from src.dataset import load_video_records
from src.detector_tracker import draw_hud
from src.model import load_checkpoint
from src.postprocess import ChunkDecision, OnlineDumpingPostprocessor
from src.waste_tracker import NewWasteTracker, WasteDetector, WasteTrack, draw_waste_tracks
from test import _clip_to_tensor, _predict_chunk_prob

Chunks = dict[str, list[tuple[float, float, float]]]


def fuse_action_and_waste(
    p_act: float,
    w_score: float,
    boost: float,
    min_act: float,
) -> float:
    """Combina causalmente probabilita' action e score di nuovo rifiuto stazionario."""
    if w_score <= 0.0 or p_act < min_act:
        return float(p_act)
    return float(min(1.0, p_act + boost * w_score))


def extract_waste_scores_for_video(
    video_path: Path,
    chunk_windows: Sequence[tuple[float, float]],
    detector: WasteDetector,
    tracker: NewWasteTracker,
    target_fps: float = config.TARGET_FPS,
    lookback_sec: float = 1.5,
) -> list[float]:
    """Estrae in modo causale a `target_fps` gli score `w_score` allineati ai chunk del video."""
    tracker.reset()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = 30.0

    next_sample_t = 0.0
    frame_idx = 0
    try:
        while True:
            if not cap.grab():
                break
            ts = frame_idx / fps
            frame_idx += 1
            if ts + 1e-6 >= next_sample_t:
                ok, frame_bgr = cap.retrieve()
                if not ok or frame_bgr is None:
                    break
                dets = detector.predict(frame_bgr)
                tracker.update(frame_bgr, dets, ts)
                while ts + 1e-6 >= next_sample_t:
                    next_sample_t += 1.0 / target_fps
    finally:
        cap.release()

    return [
        tracker.chunk_new_waste_score(float(t0), float(t1), lookback_sec=lookback_sec)
        for t0, t1 in chunk_windows
    ]


def run_waste_fusion_cv(args: argparse.Namespace) -> None:
    """Valuta su dataset/train/ (400 video OOF, val/ intoccato) l'impatto causale di YOLO-Waste."""
    action_chunks, fold_of = load_oof_json_chunks(args.action_cv_dir, folds=args.folds)
    records = load_video_records(config.TRAIN_DIR)
    rec_by_stem = {r.stem: r for r in records if r.stem in action_chunks}
    stems = sorted(rec_by_stem)

    cache_path = Path(args.waste_cache)
    waste_scores: dict[str, list[float]] = {}
    if cache_path.is_file() and not args.recompute_cache:
        waste_scores = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"[Cache] Caricati score YOLO-Waste per {len(waste_scores)} video da {cache_path}")

    missing = [s for s in stems if s not in waste_scores]
    if missing:
        device = "0" if torch.cuda.is_available() else "cpu"
        detector = WasteDetector(
            weights=args.yolo_waste, conf=args.yolo_conf, imgsz=args.yolo_imgsz, device=device
        )
        tracker = NewWasteTracker(min_conf=args.yolo_conf)
        print(f"Estrazione score YOLO-Waste su {len(missing)} video di train/ (device={device})...")
        for idx, stem in enumerate(missing, 1):
            windows = [(c[0], c[1]) for c in action_chunks[stem]]
            waste_scores[stem] = extract_waste_scores_for_video(
                rec_by_stem[stem].video_path,
                windows,
                detector=detector,
                tracker=tracker,
                lookback_sec=args.lookback_sec,
            )
            if idx % 25 == 0 or idx == len(missing):
                print(f"    elaborati {idx}/{len(missing)} video...")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(waste_scores), encoding="utf-8")
        print(f"[Cache] Salvati {len(waste_scores)} video in {cache_path}")

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in stems}

    print(f"\n=== FUSIONE CAUSALE YOLO-WASTE + {args.action_cv_dir.name} ({len(stems)} video train/, val/ intoccato) ===")
    baseline_rows: dict[str, Any] = {}
    for thr in (0.45, 0.50):
        base_m = _metrics(evaluate_pooled({s: action_chunks[s] for s in stems}, gt, thr))
        print(_row(f"Action@{thr:.2f}", base_m))
        baseline_rows[f"{thr:.2f}"] = base_m

    best_key = (-1.0, -99.0)
    best_cfg: dict[str, Any] = {}
    best_chunks: Chunks | None = None
    grid_rows: list[dict[str, Any]] = []

    for boost in (0.15, 0.25, 0.35):
        for min_act in (0.15, 0.25):
            fused: Chunks = {}
            for s in stems:
                w_list = waste_scores.get(s, [])
                fused[s] = [
                    (
                        t0,
                        t1,
                        fuse_action_and_waste(
                            p_act,
                            w_list[i] if i < len(w_list) else 0.0,
                            boost=boost,
                            min_act=min_act,
                        ),
                    )
                    for i, (t0, t1, p_act) in enumerate(action_chunks[s])
                ]
            for thr in (0.45, 0.50):
                evals = evaluate_pooled(fused, gt, thr)
                m = _metrics(evals)
                print(_row(f"b={boost:.2f} m={min_act:.2f} @{thr:.2f}", m))
                grid_rows.append(
                    {
                        "boost": boost,
                        "min_act": min_act,
                        "threshold": thr,
                        "f1": float(m["f1"]),
                        "precision": float(m["precision"]),
                        "recall": float(m["recall"]),
                        "delay_abs_mean": m["delay_abs_mean"],
                        "status_counts": m.get("status_counts", {}),
                    }
                )
                d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
                key = (float(m["f1"]), -d_val)
                if key > best_key:
                    best_key = key
                    best_cfg = {"boost": boost, "min_act": min_act, "threshold": thr, "metrics": m}
                    best_chunks = fused

    if best_chunks is not None:
        thr_best = float(best_cfg["threshold"])
        evals_best = evaluate_pooled(best_chunks, gt, thr_best)
        lo, hi = bootstrap_f1_ci(evals_best, n_boot=args.bootstrap)
        print(
            f"\n>>> Migliore OOF: boost={best_cfg['boost']:.2f}, min_act={best_cfg['min_act']:.2f}, "
            f"thr={thr_best:.2f} -> F1={best_cfg['metrics']['f1']:.4f} (IC 95%: [{lo:.4f}, {hi:.4f}])"
        )
        best_cfg["f1_ci95"] = [lo, hi]
        best_cfg["f1_per_fold"] = [
            float(_metrics([e for e in evals_best if fold_of.get(e.stem) == k])["f1"])
            for k in range(args.folds)
        ]

    report_path = Path(args.report_json)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "n_videos": len(stems),
                "action_cv_dir": str(args.action_cv_dir),
                "yolo_waste": str(args.yolo_waste),
                "baseline": baseline_rows,
                "grid": grid_rows,
                "best": best_cfg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Report salvato in: {report_path}")


def run_debug_video(args: argparse.Namespace) -> None:
    """Modalita' streaming su singolo video con bounding box fissi sui nuovi rifiuti confermati."""
    if args.action_weights is None:
        raise ValueError("Passa --action-weights nella modalita' --video.")
    video_path = Path(args.video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video non trovato: {video_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(args.action_weights, device=device)
    model.eval()

    detector = WasteDetector(
        weights=args.yolo_waste,
        conf=args.yolo_conf,
        imgsz=args.yolo_imgsz,
        device="0" if device.type == "cuda" else "cpu",
    )
    tracker = NewWasteTracker(min_conf=args.yolo_conf)
    postprocessor = OnlineDumpingPostprocessor(
        threshold=args.threshold, persistence_k=1, smooth_prev=False, onset_rule=config.ONSET_RULE
    )

    cfg = meta.get("config", {})
    clip_len = int(cfg.get("clip_len", config.CLIP_LEN))
    target_fps = float(cfg.get("target_fps", config.TARGET_FPS))
    img_size = int(cfg.get("img_size", meta.get("img_size", config.IMG_SIZE)))
    mean_t = torch.tensor(meta.get("mean", cfg.get("mean", config.MEAN)), dtype=torch.float32).view(3, 1, 1, 1)
    std_t = torch.tensor(meta.get("std", cfg.get("std", config.STD)), dtype=torch.float32).view(3, 1, 1, 1)
    stride_steps = max(1, int(round(float(cfg.get("stride_sec", config.STRIDE_SEC)) * target_fps)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{video_path.stem}_waste_annotated.mp4"
    out_txt = out_dir / f"{video_path.stem}.txt"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_buf: deque[np.ndarray] = deque(maxlen=clip_len)
    time_buf: deque[float] = deque(maxlen=clip_len)
    confirmed_tracks: list[WasteTrack] = []
    last_decision: ChunkDecision | None = None
    next_sample_t = 0.0
    samples_since_eval = 0
    frame_idx = 0

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                break
            ts = frame_idx / fps
            frame_idx += 1

            while ts + 1e-6 >= next_sample_t:
                dets = detector.predict(frame_bgr)
                confirmed_tracks = tracker.update(frame_bgr, dets, ts)
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_buf.append(cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA))
                time_buf.append(ts)
                samples_since_eval += 1
                next_sample_t += 1.0 / target_fps

                if len(time_buf) == clip_len and samples_since_eval >= stride_steps:
                    t0 = time_buf[0]
                    t1 = max(t0 + clip_len / target_fps, ts)
                    p_act = _predict_chunk_prob(model, list(frame_buf), mean_t, std_t, device)
                    w_score = tracker.chunk_new_waste_score(t0, t1, lookback_sec=args.lookback_sec)
                    p_eff = fuse_action_and_waste(p_act, w_score, boost=args.boost, min_act=args.min_act)
                    last_decision = postprocessor.update(p_eff, t_start=t0, t_end=t1)
                    samples_since_eval = 0
                    print(
                        f"  [{video_path.stem}] [{t0:5.2f}s->{t1:5.2f}s] "
                        f"act={p_act:.3f} waste={w_score:.3f} fused={p_eff:.3f}"
                        + (f" >>> ONSET={last_decision.onset}s" if last_decision.triggered_here else "")
                    )

            vis = draw_waste_tracks(frame_bgr, confirmed_tracks)
            vis = draw_hud(
                vis,
                timestamp_sec=ts,
                tracks=[],
                last_prob=last_decision.smoothed_prob if last_decision else None,
                threshold=args.threshold,
                chunk_range=(last_decision.t_start, last_decision.t_end) if last_decision else None,
                onset=postprocessor.onset,
            )
            writer.write(vis)
    finally:
        cap.release()

    if postprocessor.onset is None and len(time_buf) > 0:
        if last_decision is None or samples_since_eval >= max(1, clip_len // 3):
            frames = list(frame_buf)
            while len(frames) < clip_len:
                frames.append(frames[-1])
            t0 = time_buf[0]
            t1 = time_buf[-1]
            p_act = _predict_chunk_prob(model, frames, mean_t, std_t, device)
            w_score = tracker.chunk_new_waste_score(t0, t1, lookback_sec=args.lookback_sec)
            p_eff = fuse_action_and_waste(p_act, w_score, boost=args.boost, min_act=args.min_act)
            last_decision = postprocessor.update(p_eff, t_start=t0, t_end=t1)
            print(
                f"  [{video_path.stem}] [{t0:5.2f}s->{t1:5.2f}s] [tail] "
                f"act={p_act:.3f} waste={w_score:.3f} fused={p_eff:.3f}"
                + (f" >>> ONSET={last_decision.onset}s" if last_decision.triggered_here else "")
            )

    writer.release()

    with out_txt.open("w", encoding="utf-8") as f:
        if postprocessor.onset is not None:
            f.write(str(postprocessor.onset))
    print(f"Video annotato salvato in: {out_mp4}")
    print(f"Output .txt salvato in   : {out_txt} -> {postprocessor.onset!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fusione causale YOLO-Waste + Action Model")
    p.add_argument("--yolo-waste", type=Path, default=Path("weights/yolo_waste.pt"))
    p.add_argument("--yolo-conf", type=float, default=0.25)
    p.add_argument("--yolo-imgsz", type=int, default=640)
    p.add_argument("--lookback-sec", type=float, default=1.5)
    # Modalita' CV OOF (dataset/train/)
    p.add_argument("--action-cv-dir", type=Path, default=Path("results_cv/videomae_base_ssv2_v3"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--waste-cache", type=Path, default=Path("results_cv/waste_tracks_train.json"))
    p.add_argument("--recompute-cache", action="store_true")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--report-json", type=Path, default=Path("results_cv/waste_fusion_report.json"))
    # Modalita' Debug singolo video
    p.add_argument("--video", type=Path, default=None)
    p.add_argument("--action-weights", type=Path, default=None)
    p.add_argument("--threshold", type=float, default=0.45)
    p.add_argument("--boost", type=float, default=0.25)
    p.add_argument("--min-act", type=float, default=0.20)
    p.add_argument("--out-dir", type=Path, default=Path("results_debug"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.video is not None:
        run_debug_video(args)
    else:
        run_waste_fusion_cv(args)


if __name__ == "__main__":
    main()
