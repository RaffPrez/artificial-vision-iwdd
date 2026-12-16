"""Valutazione Holdout-first + Val e Debug Visuale per la pipeline Actor-Centric Crop-Tube.

Modalita' 1 — Valutazione ufficiale (Holdout 80 video -> Val 100 video, eval.py --strict):
    python -u eval_tube.py \
      --weights weights/s3d_tube.pt \
      --videos /content/val_local/videos \
      --labels /content/val_local/labels \
      --out-dir results_s3d_tube

Modalita' 2 — Debug visuale su un singolo video (mostra attore colpevole + box rifiuto bloccata):
    python -u eval_tube.py \
      --weights weights/s3d_tube.pt \
      --video dataset/val/videos/vid0084.mp4 \
      --out-dir results_debug --show
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

import config
import eval as ev
from debug_video import _CompatVideoWriter, _load_optional_gt
from src.crop_tube import TubeChunkDecision, analyze_video_tube_streaming
from src.dataset import load_video_records, split_records_stratified
from src.detector_tracker import ActorDetectorTracker, TrackedObject, draw_hud
from src.model import load_checkpoint
from src.postprocess import OnlineDumpingPostprocessor


def _extract_tube_scores(
    video_paths: list[Path],
    model: torch.nn.Module,
    meta: dict[str, Any],
    detector: ActorDetectorTracker,
    device: torch.device,
    max_actors: int,
    tube_scale: float,
    include_full_frame: bool,
) -> dict[str, list[tuple[float, float, float]]]:
    out: dict[str, list[tuple[float, float, float]]] = {}
    pp = OnlineDumpingPostprocessor(threshold=1.1, persistence_k=1, smooth_prev=False)
    for idx, vp in enumerate(video_paths, 1):
        _, decisions, _ = analyze_video_tube_streaming(
            video_path=vp,
            model=model,
            meta=meta,
            detector=detector,
            device=device,
            postprocessor=pp,
            max_actors=max_actors,
            tube_scale=tube_scale,
            include_full_frame=include_full_frame,
            verbose=False,
        )
        out[vp.stem] = [(d.decision.t_start, d.decision.t_end, d.decision.raw_prob) for d in decisions]
        if idx % 25 == 0 or idx == len(video_paths):
            print(f"    elaborati {idx}/{len(video_paths)} video...")
    return out


def _score_chunks(
    video_chunks: dict[str, list[tuple[float, float, float]]],
    gt: dict[str, Any],
    threshold: float,
    gpu_gib: float | None = None,
    write_dir: Path | None = None,
) -> dict[str, Any]:
    def _run_eval(out_dir: Path) -> dict[str, Any]:
        for stem, chunks in video_chunks.items():
            pp = OnlineDumpingPostprocessor(
                threshold=threshold,
                persistence_k=1,
                smooth_prev=False,
                onset_rule=config.ONSET_RULE,
            )
            for t_start, t_end, prob in chunks:
                pp.update(prob, t_start=t_start, t_end=t_end)
            with (out_dir / f"{stem}.txt").open("w", encoding="utf-8") as f:
                if pp.onset is not None:
                    f.write(str(pp.onset))

        evals = [
            ev.evaluate_video(s, d, str(out_dir), delta_t=5.0, t_max=10.0)
            for s, d in gt.items()
        ]
        summary = ev.compute_metrics(evals, t_max=10.0, m_target=2.0, gpu_gib=gpu_gib)
        summary["by_event_type"] = ev.group_breakdown(evals, "event_type", t_max=10.0, m_target=2.0)
        summary["by_time_of_day"] = ev.group_breakdown(evals, "time_of_day", t_max=10.0, m_target=2.0)
        summary["gpu_gib"] = gpu_gib
        return summary

    if write_dir is not None:
        write_dir.mkdir(parents=True, exist_ok=True)
        return _run_eval(write_dir)
    with tempfile.TemporaryDirectory() as tmp:
        return _run_eval(Path(tmp))


def _fmt_row(name: str, m: dict[str, Any]) -> str:
    d_str = f"{m['delay_abs_mean']:.3f}s" if m["delay_abs_mean"] is not None else "N/A"
    st_r = m["by_event_type"].get("static dumping", {}).get("recall", 0.0)
    dy_r = m["by_event_type"].get("dynamic dumping", {}).get("recall", 0.0)
    day_f1 = m["by_time_of_day"].get("day", {}).get("f1", 0.0)
    night_f1 = m["by_time_of_day"].get("night", {}).get("f1", 0.0)
    sc = m.get("status_counts", {})
    e = sc.get("mislocalized_early", 0)
    fa = sc.get("false_alarm", 0)
    ms = sc.get("missed", 0)
    vram = f"{m['gpu_gib']:.3f}G" if m.get("gpu_gib") is not None else "CPU"
    return (
        f"{name:<30} | F1={m['f1']:.4f} | P={m['precision']:.3f} R={m['recall']:.3f} | "
        f"D={d_str:<7} | stR={st_r:.3f} dyR={dy_r:.3f} | "
        f"day={day_f1:.3f} night={night_f1:.3f} | e={e} fa={fa} m={ms} | {vram}"
    )


def _run_single_video_debug(
    args: argparse.Namespace,
    model: torch.nn.Module,
    meta: dict[str, Any],
    detector: ActorDetectorTracker,
    device: torch.device,
) -> None:
    video_path = args.video
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    out_mp4 = args.out_dir / f"{video_path.stem}_tube_annotated.mp4"
    writer = _CompatVideoWriter(out_mp4, fps=fps, width=w, height=h)
    pp = OnlineDumpingPostprocessor(threshold=args.threshold, persistence_k=1, smooth_prev=False)

    def _on_frame(
        frame_bgr: np.ndarray,
        t_sec: float,
        tracks: list[TrackedObject],
        last_tdec: TubeChunkDecision | None,
        locked_waste_box: tuple[int, int, int, int] | None,
        post: OnlineDumpingPostprocessor,
    ) -> None:
        canvas = frame_bgr.copy()
        # Evidenzia il ROI del tubo vincente quando supera la soglia
        if last_tdec is not None and last_tdec.winning_tube is not None:
            prob = last_tdec.decision.raw_prob
            if prob >= args.threshold:
                rx1, ry1, rx2, ry2 = last_tdec.winning_tube.roi
                cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 200, 255), 2)
                who = (
                    f"TUBE {last_tdec.winning_tube.label}#{last_tdec.winning_tube.track_id} ({prob:.2f})"
                    if last_tdec.winning_tube.track_id is not None
                    else f"TUBE {last_tdec.winning_tube.label} ({prob:.2f})"
                )
                cv2.putText(canvas, who, (rx1, max(22, ry1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)

        # Box persistente sul rifiuto localizzato SOLO dentro il ROI dell'attore colpevole
        if locked_waste_box is not None:
            wx1, wy1, wx2, wy2 = locked_waste_box
            cv2.rectangle(canvas, (wx1, wy1), (wx2, wy2), (0, 0, 255), 3)
            cv2.putText(canvas, "RIFIUTO RILEVATO", (wx1, max(24, wy1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)

        last_prob = last_tdec.decision.raw_prob if last_tdec is not None else None
        chunk_range = (last_tdec.decision.t_start, last_tdec.decision.t_end) if last_tdec is not None else None
        annotated = draw_hud(
            frame_bgr=canvas,
            timestamp_sec=t_sec,
            tracks=tracks,
            last_prob=last_prob,
            threshold=args.threshold,
            chunk_range=chunk_range,
            onset=post.onset,
        )
        writer.write(annotated)
        if args.show:
            cv2.imshow("IWDD Crop-Tube Debug (Q per uscire)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

    print(f"\nAnalisi Crop-Tube di: {video_path}")
    try:
        onset, _, locked_box = analyze_video_tube_streaming(
            video_path=video_path,
            model=model,
            meta=meta,
            detector=detector,
            device=device,
            postprocessor=pp,
            max_actors=args.max_actors,
            tube_scale=args.tube_scale,
            include_full_frame=not args.no_full_frame,
            verbose=True,
            frame_callback=_on_frame,
        )
    except KeyboardInterrupt:
        onset = pp.onset
        locked_box = None
    finally:
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    out_txt = args.out_dir / f"{video_path.stem}.txt"
    with out_txt.open("w", encoding="utf-8") as f:
        if onset is not None:
            f.write(str(onset))

    print(f"\nVideo annotato salvato in : {out_mp4}")
    print(f"Output ufficiale .txt    : {out_txt} -> {onset}")
    print(f"Zona rifiuto bloccata    : {locked_box}")
    gt_info = _load_optional_gt(video_path)
    if gt_info:
        print(f"Ground truth reale       : {gt_info}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valutazione e Debug Actor-Centric Crop-Tube")
    parser.add_argument("--weights", type=Path, default=config.WEIGHTS_DIR / "s3d_tube.pt")
    parser.add_argument("--yolo-weights", type=str, default="yolov8n.pt")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml")
    parser.add_argument("--max-actors", type=int, default=4)
    parser.add_argument("--tube-scale", type=float, default=2.4)
    parser.add_argument("--no-full-frame", action="store_true", help="Valuta solo i tubi attori senza full-frame")
    parser.add_argument("--threshold", type=float, default=config.THRESHOLD)
    parser.add_argument("--video", type=Path, default=None, help="Singolo video .mp4 per debug visuale")
    parser.add_argument("--videos", type=Path, default=config.VAL_DIR / "videos")
    parser.add_argument("--labels", type=Path, default=config.VAL_DIR / "labels")
    parser.add_argument("--train-dir", type=Path, default=config.TRAIN_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("results_s3d_tube"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model, meta = load_checkpoint(args.weights, device=device)
    detector = ActorDetectorTracker(
        weights=args.yolo_weights,
        tracker=args.tracker,
        device="0" if device.type == "cuda" else "cpu",
    )

    if args.video is not None:
        _run_single_video_debug(args, model, meta, detector, device)
        return

    print(f"Device: {device} | Modello Tube: {args.weights} | YOLO: {args.yolo_weights}")
    inc_ff = not args.no_full_frame

    # 1) Holdout (80 video)
    all_recs = load_video_records(args.train_dir)
    _, hold_recs = split_records_stratified(all_recs, holdout_frac=config.HOLDOUT_FRAC, seed=config.SEED)
    hold_paths = [r.video_path for r in hold_recs]
    hold_gt_all = ev.load_ground_truth(str(args.train_dir / "labels"))
    hold_gt = {r.stem: hold_gt_all[r.stem] for r in hold_recs}

    print(f"\n[1/2] Valutazione su HOLDOUT ({len(hold_paths)} video)...")
    hold_chunks = _extract_tube_scores(
        hold_paths, model, meta, detector, device, args.max_actors, args.tube_scale, inc_ff
    )
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

    print("\n--- RISULTATI SU HOLDOUT (80 video) ---")
    best_thr = 0.50
    best_m = None
    for thr in (0.45, 0.50, 0.55, 0.60, 0.65):
        m = _score_chunks(hold_chunks, hold_gt, thr, gpu_gib=peak_gib)
        print(_fmt_row(f"s3d_tube (thr={thr:.2f})", m))
        if best_m is None or (m["f1"], -(m["delay_abs_mean"] or 99.0)) > (best_m["f1"], -(best_m["delay_abs_mean"] or 99.0)):
            best_m = m
            best_thr = thr
    print(f"=> Miglior soglia su HOLDOUT: thr={best_thr:.2f} (Holdout F1={best_m['f1']:.4f})")

    # 2) Verifica pulita su VAL (100 video)
    val_paths = sorted(p for p in args.videos.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    val_gt = ev.load_ground_truth(str(args.labels))
    print(f"\n[2/2] Verifica pulita su VAL ({len(val_paths)} video)...")
    val_chunks = _extract_tube_scores(
        val_paths, model, meta, detector, device, args.max_actors, args.tube_scale, inc_ff
    )
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

    m_val_050 = _score_chunks(val_chunks, val_gt, 0.50, gpu_gib=peak_gib, write_dir=args.out_dir)
    m_val_best = _score_chunks(val_chunks, val_gt, best_thr, gpu_gib=peak_gib)

    print("\n--- VERIFICA PULITA SU VAL (100 video) ---")
    print(_fmt_row("s3d_tube (thr=0.50)", m_val_050))
    if abs(best_thr - 0.50) > 1e-6:
        print(_fmt_row(f"s3d_tube (holdout thr={best_thr:.2f})", m_val_best))

    summary = {
        "weights": str(args.weights),
        "yolo_weights": args.yolo_weights,
        "holdout_best_thr": best_thr,
        "peak_gpu_gib": peak_gib,
        "val_thr_050": m_val_050,
        "val_holdout_best": m_val_best,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "tube_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPredizioni e report salvati in: {args.out_dir}")


if __name__ == "__main__":
    main()
