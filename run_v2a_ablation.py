"""Ablation sistematica Passo 1 (v2a a zero ri-training su r2plus1d_v1.pt).

Esegue in un solo comando su Colab (o locale):
  A) Solo smoothing causale (--smooth-prev)
  B) Smoothing + Gating YOLOv8n + ByteTrack
  C) Sweep soglia & persistenza (con verifica anche sull'holdout interno di train/)
  D) Confronto "one factor at a time" su Detector (yolov8n/s, yolo11n/s) e Tracker (ByteTrack, BoT-SORT)

Salva i risultati ufficiali del miglior run v2a in results_v2a/ e stampa la tabella
pronta per EXPERIMENTS.md.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import torch

import config
import eval as ev
from src.dataset import load_video_records, split_records_stratified
from src.detector_tracker import ActorDetectorTracker
from src.model import load_checkpoint
from src.postprocess import OnlineDumpingPostprocessor
from test import analyze_video_streaming, resolve_action_weights


def _extract_video_chunks(
    video_paths: list[Path],
    model: torch.nn.Module,
    meta: dict[str, Any],
    device: torch.device,
    detector: ActorDetectorTracker | None,
) -> tuple[dict[str, list[tuple[float, float, float, bool | None]]], float | None]:
    """Estrae (t_start, t_end, raw_prob, actor_present) una sola volta per ogni video."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    dummy_pp = OnlineDumpingPostprocessor(threshold=0.5, persistence_k=1, smooth_prev=False)
    records: dict[str, list[tuple[float, float, float, bool | None]]] = {}
    for idx, vp in enumerate(video_paths, 1):
        _, decisions = analyze_video_streaming(
            video_path=vp,
            model=model,
            meta=meta,
            device=device,
            postprocessor=dummy_pp,
            detector=detector,
            yolo_every_frame=False,
            verbose=False,
        )
        records[vp.stem] = [
            (d.t_start, d.t_end, d.raw_prob, d.actor_present) for d in decisions
        ]
        if idx % 25 == 0 or idx == len(video_paths):
            print(f"    elaborati {idx}/{len(video_paths)} video...")

    peak_gib = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if device.type == "cuda"
        else None
    )
    return records, peak_gib


def _score_from_chunks(
    chunk_map: dict[str, list[tuple[float, float, float, bool | None]]],
    gt: dict[str, dict[str, Any]],
    threshold: float,
    persistence_k: int,
    smooth_prev: bool,
    no_actor_factor: float = 0.25,
    gpu_gib: float | None = None,
    write_dir: Path | None = None,
) -> dict[str, Any]:
    """Valuta una configurazione di post-processing usando le metriche ufficiali eval.py."""
    pp = OnlineDumpingPostprocessor(
        threshold=threshold,
        persistence_k=persistence_k,
        smooth_prev=smooth_prev,
        onset_rule=config.ONSET_RULE,
        no_actor_factor=no_actor_factor,
    )

    def _run_eval(out_dir: Path) -> dict[str, Any]:
        for stem, chunks in chunk_map.items():
            pp.reset()
            for t0, t1, raw_p, actor in chunks:
                pp.update(raw_p, t_start=t0, t_end=t1, actor_present=actor)
            with (out_dir / f"{stem}.txt").open("w", encoding="utf-8") as f:
                if pp.onset is not None:
                    f.write(str(pp.onset))

        evals = [
            ev.evaluate_video(s, d, str(out_dir), delta_t=5.0, t_max=10.0)
            for s, d in gt.items()
        ]
        summary = ev.compute_metrics(evals, t_max=10.0, m_target=2.0, gpu_gib=gpu_gib)
        by_event = ev.group_breakdown(evals, "event_type", t_max=10.0, m_target=2.0)
        summary["static_r"] = by_event.get("static dumping", {}).get("recall", 0.0)
        summary["dynamic_r"] = by_event.get("dynamic dumping", {}).get("recall", 0.0)
        return summary

    if write_dir is not None:
        write_dir.mkdir(parents=True, exist_ok=True)
        return _run_eval(write_dir)

    with tempfile.TemporaryDirectory() as tmp:
        return _run_eval(Path(tmp))


def _print_row(name: str, m: dict[str, Any]) -> None:
    sc = m["status_counts"]
    early = sc.get("mislocalized_early", 0)
    fa = sc.get("false_alarm", 0)
    delay = f"{m['delay_abs_mean']:.3f}s" if m["delay_abs_mean"] is not None else "N/A"
    vram = f"{m['gpu_gib']:.3f}" if m["gpu_gib"] is not None else "CPU"
    print(
        f"{name:<34} | F1={m['f1']:.4f} | P={m['precision']:.3f} R={m['recall']:.3f} | "
        f"D={delay:<7} | stR={m['static_r']:.3f} dyR={m['dynamic_r']:.3f} | "
        f"early={early:<2} FA={fa:<2} | VRAM={vram}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablation Passo 1 (v2a su val e holdout)")
    parser.add_argument("--weights", type=Path, default=None, help="Checkpoint action (.pt)")
    parser.add_argument("--videos", type=Path, default=config.VAL_DIR / "videos")
    parser.add_argument("--labels", type=Path, default=config.VAL_DIR / "labels")
    parser.add_argument("--out-dir", type=Path, default=Path("results_v2a"))
    parser.add_argument(
        "--detectors",
        nargs="+",
        default=["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo11s.pt"],
        help="Detector da confrontare nello Step 1D",
    )
    parser.add_argument(
        "--trackers",
        nargs="+",
        default=["bytetrack.yaml", "botsort.yaml"],
        help="Tracker da confrontare nello Step 1D",
    )
    parser.add_argument("--skip-detector-sweep", action="store_true", help="Salta confronto 1D (solo A/B/C)")
    parser.add_argument("--check-holdout", action="store_true", help="Verifica soglia anche su holdout train/")
    parser.add_argument("--max-videos", type=int, default=None, help="Limita numero video per test rapidi")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = resolve_action_weights(args.weights)
    model, meta = load_checkpoint(weights_path, device=device)

    gt = ev.load_ground_truth(str(args.labels))
    video_paths = sorted(p for p in args.videos.iterdir() if p.suffix.lower() == ".mp4")
    if args.max_videos is not None:
        video_paths = video_paths[: args.max_videos]
        gt = {vp.stem: gt[vp.stem] for vp in video_paths if vp.stem in gt}

    print(f"Modello: {weights_path.name} su {device} | Video valutati: {len(video_paths)}")
    if device.type != "cuda":
        print("[AVVISO] Stai girando su CPU! Su Colab attiva Runtime -> GPU T4 per completare 10x piu' velocemente.\n")
    else:
        print()

    # 1. Estrazione chunk base senza YOLO (per E01, Step 1A e sweep senza gating)
    print("[1/3] Estrazione score grezzi senza YOLO (E01 / Step 1A)...")
    base_chunks, vram_base = _extract_video_chunks(video_paths, model, meta, device, detector=None)

    print("\n--- RISULTATI STEP 1A (Solo Post-Processing senza YOLO) ---")
    m_e01 = _score_from_chunks(base_chunks, gt, 0.50, 1, False, gpu_gib=vram_base)
    _print_row("E01 baseline (k=1, smooth=False)", m_e01)

    m_1a = _score_from_chunks(base_chunks, gt, 0.50, 1, True, gpu_gib=vram_base)
    _print_row("1A smooth_prev=True (thr=0.50)", m_1a)

    best_no_yolo_m = m_e01
    best_no_yolo_cfg = (0.50, 1, False)
    for thr in (0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        m_ny = _score_from_chunks(base_chunks, gt, thr, 1, False, gpu_gib=vram_base)
        _print_row(f"1A-thr (no YOLO) thr={thr:.2f}", m_ny)
        if (m_ny["f1"], -(m_ny["delay_abs_mean"] or 99.0)) > (
            best_no_yolo_m["f1"], -(best_no_yolo_m["delay_abs_mean"] or 99.0)
        ):
            best_no_yolo_m = m_ny
            best_no_yolo_cfg = (thr, 1, False)
    print(f"=> Miglior senza YOLO: thr={best_no_yolo_cfg[0]:.2f} (F1={best_no_yolo_m['f1']:.4f})")

    # 2. Step 1B + 1C su yolov8n + ByteTrack
    print("\n[2/3] Estrazione con YOLOv8n + ByteTrack (Step 1B / 1C)...")
    det_v8n = ActorDetectorTracker(
        weights="yolov8n.pt",
        tracker="bytetrack.yaml",
        device="0" if device.type == "cuda" else "cpu",
    )
    v8n_chunks, vram_v8n = _extract_video_chunks(video_paths, model, meta, device, detector=det_v8n)

    print("\n--- RISULTATI STEP 1B & 1C (YOLOv8n+ByteTrack + Sweep Soglia/Persistenza) ---")
    m_1b = _score_from_chunks(v8n_chunks, gt, 0.50, 1, True, gpu_gib=vram_v8n)
    _print_row("1B yolov8n+ByteTrack (thr=0.50)", m_1b)

    best_cfg = (0.50, 1, True)
    best_m = m_1b
    for smooth in (True, False):
        for k in (1, 2):
            for thr in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
                m = _score_from_chunks(v8n_chunks, gt, thr, k, smooth, gpu_gib=vram_v8n)
                tag = f"1C thr={thr:.2f} k={k} sm={int(smooth)}"
                _print_row(tag, m)
                if (m["f1"], - (m["delay_abs_mean"] or 99.0)) > (
                    best_m["f1"], - (best_m["delay_abs_mean"] or 99.0)
                ):
                    best_m = m
                    best_cfg = (thr, k, smooth)

    best_thr, best_k, best_smooth = best_cfg
    print(f"\n=> Miglior post-processing su 1C: thr={best_thr}, k={best_k}, smooth={best_smooth} (F1={best_m['f1']:.4f})")

    # 3. Step 1D: Confronto Detector x Tracker "one factor at a time"
    best_det, best_trk = "yolov8n.pt", "bytetrack.yaml"
    best_chunks = v8n_chunks
    best_vram = vram_v8n

    if not args.skip_detector_sweep:
        print("\n[3/3] Confronto Detector x Tracker (Step 1D)...")
        tracker0 = args.trackers[0]
        det_results: dict[str, tuple[dict[str, Any], dict, float | None]] = {}
        for det_name in args.detectors:
            if det_name == "yolov8n.pt" and tracker0 == "bytetrack.yaml":
                m_det = best_m
                chunks_det, vram_det = v8n_chunks, vram_v8n
            else:
                print(f"  Testing detector={det_name} tracker={tracker0}...")
                det = ActorDetectorTracker(
                    weights=det_name,
                    tracker=tracker0,
                    device="0" if device.type == "cuda" else "cpu",
                )
                chunks_det, vram_det = _extract_video_chunks(video_paths, model, meta, device, detector=det)
                m_det = _score_from_chunks(
                    chunks_det, gt, best_thr, best_k, best_smooth, gpu_gib=vram_det
                )
            det_results[det_name] = (m_det, chunks_det, vram_det)
            _print_row(f"1D-det {det_name}+{tracker0}", m_det)

        best_det = max(det_results, key=lambda k: (det_results[k][0]["f1"], -(det_results[k][0]["delay_abs_mean"] or 99.0)))
        best_chunks, best_vram = det_results[best_det][1], det_results[best_det][2]
        best_overall_m = det_results[best_det][0]

        for trk_name in args.trackers:
            if trk_name == tracker0:
                continue
            print(f"  Testing best_det={best_det} tracker={trk_name}...")
            det = ActorDetectorTracker(
                weights=best_det,
                tracker=trk_name,
                device="0" if device.type == "cuda" else "cpu",
            )
            chunks_trk, vram_trk = _extract_video_chunks(video_paths, model, meta, device, detector=det)
            m_trk = _score_from_chunks(
                chunks_trk, gt, best_thr, best_k, best_smooth, gpu_gib=vram_trk
            )
            _print_row(f"1D-trk {best_det}+{trk_name}", m_trk)
            if (m_trk["f1"], -(m_trk["delay_abs_mean"] or 99.0)) > (
                best_overall_m["f1"], -(best_overall_m["delay_abs_mean"] or 99.0)
            ):
                best_overall_m = m_trk
                best_trk = trk_name
                best_chunks = chunks_trk
                best_vram = vram_trk

    # Salvataggio ufficiale del miglior risultato (tra con-YOLO e senza-YOLO)
    use_no_yolo_winner = (best_no_yolo_m["f1"], -(best_no_yolo_m["delay_abs_mean"] or 99.0)) >= (
        best_m["f1"], -(best_m["delay_abs_mean"] or 99.0)
    )
    if args.skip_detector_sweep and use_no_yolo_winner:
        final_det, final_trk = "none", "none"
        final_thr, final_k, final_smooth = best_no_yolo_cfg
        final_chunks, final_vram = base_chunks, vram_base
    elif not args.skip_detector_sweep and (best_no_yolo_m["f1"], -(best_no_yolo_m["delay_abs_mean"] or 99.0)) > (
        best_overall_m["f1"], -(best_overall_m["delay_abs_mean"] or 99.0)
    ):
        final_det, final_trk = "none", "none"
        final_thr, final_k, final_smooth = best_no_yolo_cfg
        final_chunks, final_vram = base_chunks, vram_base
    else:
        final_det, final_trk = best_det, best_trk
        final_thr, final_k, final_smooth = best_thr, best_k, best_smooth
        final_chunks, final_vram = best_chunks, best_vram

    final_m = _score_from_chunks(
        final_chunks,
        gt,
        final_thr,
        final_k,
        final_smooth,
        gpu_gib=final_vram,
        write_dir=args.out_dir,
    )
    summary_payload = {
        "best_detector": final_det,
        "best_tracker": final_trk,
        "threshold": final_thr,
        "persistence_k": final_k,
        "smooth_prev": final_smooth,
        "metrics": final_m,
    }
    (args.out_dir / "v2a_best_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    print(f"\nMiglior risultato salvato in {args.out_dir}: det={final_det} trk={final_trk} thr={final_thr} | F1={final_m['f1']:.4f}")

    # Verifica anti-overfitting opzionale sull'holdout interno di train/
    if args.check_holdout:
        print("\n[Check Holdout] Verifica configurazione scelta su 20% holdout di dataset/train/...")
        all_train_recs = load_video_records(config.TRAIN_DIR)
        _, holdout_recs = split_records_stratified(all_train_recs, holdout_frac=config.HOLDOUT_FRAC, seed=config.SEED)
        holdout_paths = [r.video_path for r in holdout_recs]
        holdout_gt = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
        holdout_gt = {r.stem: holdout_gt[r.stem] for r in holdout_recs}
        det_hold = (
            ActorDetectorTracker(
                weights=final_det,
                tracker=final_trk,
                device="0" if device.type == "cuda" else "cpu",
            )
            if final_det != "none"
            else None
        )
        hold_chunks, hold_vram = _extract_video_chunks(holdout_paths, model, meta, device, detector=det_hold)
        m_hold_base = _score_from_chunks(hold_chunks, holdout_gt, 0.50, 1, False, gpu_gib=hold_vram)
        m_hold_best = _score_from_chunks(hold_chunks, holdout_gt, final_thr, final_k, final_smooth, gpu_gib=hold_vram)
        _print_row("Holdout baseline (0.50, k=1)", m_hold_base)
        _print_row("Holdout best config", m_hold_best)


if __name__ == "__main__":
    main()
