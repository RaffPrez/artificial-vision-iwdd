"""Esperimento 1: Causal Flip-TTA + Motion-Zoom 2x (zero ri-training, val/ intoccato).

Estrae una sola volta per fold [t_start, t_end, p_full, p_flip, p_zoom, motion_peak]
su tutti i 400 video di `dataset/train/` riusando i checkpoint `fold0..4.pt`, poi
confronta in OOF:
  1. Baseline Full (`p_full`)
  2. Causal Flip-TTA (`0.5 * (p_full + p_flip)`)
  3. Flip-TTA + Motion-Zoom 2x (media pesata + boost su motion forte)
  4. Eventuale coppia con `--pair-dir` (es. `results_cv/r2plus1d_v3_kd`)

Uso (Colab):
    python -u eval_tta_zoom.py \
      --cv-dir results_cv/videomae_base_ssv2_v3 \
      --pair-dir results_cv/r2plus1d_v3_kd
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
from eval_ensemble import _blend_chunks_multi
from eval_oof_pair import load_oof_json_chunks
from run_cv import _metrics, _row, bootstrap_f1_ci, evaluate_pooled, make_stratified_folds
from src.dataset import load_video_records
from src.model import load_checkpoint
from src.tta_zoom import predict_chunk_tta_zoom

RawChunks = dict[str, list[list[float]]]
Chunks = dict[str, list[tuple[float, float, float]]]


def extract_tta_zoom_for_video(
    video_path: Path,
    model: torch.nn.Module,
    meta: dict[str, Any],
    device: torch.device,
    zoom_frac: float = 0.55,
    min_motion: float = 5.0,
) -> list[list[float]]:
    """Estrae `[t_start, t_end, p_full, p_flip, p_zoom, motion_peak]` per ogni chunk causale."""
    cfg = meta.get("config", {})
    clip_len = int(cfg.get("clip_len", config.CLIP_LEN))
    target_fps = float(cfg.get("target_fps", config.TARGET_FPS))
    img_size = int(cfg.get("img_size", meta.get("img_size", config.IMG_SIZE)))
    stride_sec = float(cfg.get("stride_sec", config.STRIDE_SEC))
    stride_steps = max(1, int(round(stride_sec * target_fps)))
    mean_t = torch.tensor(meta.get("mean", cfg.get("mean", config.MEAN)), dtype=torch.float32).view(3, 1, 1, 1)
    std_t = torch.tensor(meta.get("std", cfg.get("std", config.STD)), dtype=torch.float32).view(3, 1, 1, 1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = 30.0

    orig_buf: deque[np.ndarray] = deque(maxlen=clip_len)
    time_buf: deque[float] = deque(maxlen=clip_len)
    out: list[list[float]] = []
    next_sample_t = 0.0
    samples_since_eval = 0
    last_timestamp = 0.0
    frame_idx = 0

    try:
        while True:
            if not cap.grab():
                break
            ts = frame_idx / fps
            last_timestamp = ts
            frame_idx += 1
            frame_bgr = None

            while ts + 1e-6 >= next_sample_t:
                if frame_bgr is None:
                    ok, frame_bgr = cap.retrieve()
                    if not ok or frame_bgr is None:
                        break
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                orig_buf.append(rgb)
                time_buf.append(ts)
                samples_since_eval += 1
                next_sample_t += 1.0 / target_fps

                if len(time_buf) == clip_len and samples_since_eval >= stride_steps:
                    t0 = float(time_buf[0])
                    t1 = float(max(t0 + clip_len / target_fps, ts))
                    pf, pfl, pz, peak = predict_chunk_tta_zoom(
                        model, list(orig_buf), img_size, mean_t, std_t, device,
                        zoom_frac=zoom_frac, min_motion=min_motion,
                    )
                    out.append([t0, t1, pf, pfl, pz, peak])
                    samples_since_eval = 0
    finally:
        cap.release()

    if len(time_buf) > 0 and (len(out) == 0 or samples_since_eval >= max(1, clip_len // 3)):
        frames = list(orig_buf)
        while len(frames) < clip_len:
            frames.append(frames[-1])
        t0 = float(time_buf[0])
        t1 = float(last_timestamp)
        pf, pfl, pz, peak = predict_chunk_tta_zoom(
            model, frames, img_size, mean_t, std_t, device,
            zoom_frac=zoom_frac, min_motion=min_motion,
        )
        out.append([t0, t1, pf, pfl, pz, peak])

    return out


def _transform_chunks(raw: RawChunks, fn) -> Chunks:
    return {
        stem: [(c[0], c[1], float(fn(c[2], c[3], c[4], c[5]))) for c in rows]
        for stem, rows in raw.items()
    }


def _detailed_summary(
    title: str,
    chunks: Chunks,
    gt: dict[str, Any],
    fold_of: dict[str, int],
    folds: int,
    thr: float,
    n_boot: int,
) -> dict[str, Any]:
    evals = evaluate_pooled(chunks, gt, thr)
    m = _metrics(evals)
    lo, hi = bootstrap_f1_ci(evals, n_boot=n_boot)
    by_ev = ev.group_breakdown(evals, "event_type", t_max=10.0, m_target=2.0)
    by_tod = ev.group_breakdown(evals, "time_of_day", t_max=10.0, m_target=2.0)
    st_r = float(by_ev.get("static dumping", {}).get("recall", 0.0))
    dy_r = float(by_ev.get("dynamic dumping", {}).get("recall", 0.0))
    day_f1 = float(by_tod.get("day", {}).get("f1", 0.0))
    night_f1 = float(by_tod.get("night", {}).get("f1", 0.0))
    per_fold = [
        float(_metrics([e for e in evals if fold_of.get(e.stem) == k])["f1"])
        for k in range(folds)
    ]
    print(f"\n>>> {title} (thr={thr:.2f})")
    print(f"    F1 pooled : {m['f1']:.4f}  (IC 95% bootstrap: [{lo:.4f}, {hi:.4f}])")
    print(f"    Breakdown : stR={st_r:.3f} dyR={dy_r:.3f} | day={day_f1:.3f} night={night_f1:.3f}")
    print(
        "    Per fold  : "
        + ", ".join(f"{x:.3f}" for x in per_fold)
        + f"  -> media {float(np.mean(per_fold)):.4f} +- {float(np.std(per_fold)):.4f}"
    )
    return {
        "threshold": thr,
        "f1": float(m["f1"]),
        "precision": float(m["precision"]),
        "recall": float(m["recall"]),
        "delay_abs_mean": m["delay_abs_mean"],
        "status_counts": m.get("status_counts", {}),
        "f1_ci95": [lo, hi],
        "breakdown": {"static_recall": st_r, "dynamic_recall": dy_r, "day_f1": day_f1, "night_f1": night_f1},
        "f1_per_fold": per_fold,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Valuta Flip-TTA + Motion-Zoom 2x su train/ OOF")
    p.add_argument("--cv-dir", type=Path, default=Path("results_cv/videomae_base_ssv2_v3"))
    p.add_argument("--pair-dir", type=Path, default=None, help="Cartella CV secondo modello (es. r2plus1d_v3_kd)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--zoom-frac", type=float, default=0.55)
    p.add_argument("--min-motion", type=float, default=5.0)
    p.add_argument("--zoom-gate", type=float, default=8.0)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--recompute", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_video_records(config.TRAIN_DIR)  # SOLO train/: val/ mai toccato
    folds = make_stratified_folds(records, args.folds, args.seed)

    raw_pooled: RawChunks = {}
    fold_of: dict[str, int] = {}
    for k in range(args.folds):
        cache_fp = args.cv_dir / f"tta_zoom_fold{k}.json"
        if cache_fp.is_file() and not args.recompute:
            fold_data = json.loads(cache_fp.read_text(encoding="utf-8"))
            print(f"[fold {k}] riuso cache {cache_fp.name} ({len(fold_data)} video).")
        else:
            ckpt = args.cv_dir / f"fold{k}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Checkpoint mancante: {ckpt}")
            print(f"[fold {k}] estraggo Flip-TTA + Motion-Zoom da {ckpt.name} ({len(folds[k])} video)...")
            model, meta = load_checkpoint(ckpt, device=device)
            model.eval()
            fold_data = {}
            for idx, rec in enumerate(folds[k], 1):
                fold_data[rec.stem] = extract_tta_zoom_for_video(
                    rec.video_path, model, meta, device,
                    zoom_frac=args.zoom_frac, min_motion=args.min_motion,
                )
                if idx % 20 == 0 or idx == len(folds[k]):
                    print(f"    elaborati {idx}/{len(folds[k])} video...")
            cache_fp.write_text(json.dumps(fold_data), encoding="utf-8")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        for stem, rows in fold_data.items():
            raw_pooled[stem] = rows
            fold_of[stem] = k

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in raw_pooled}

    chunks_full = _transform_chunks(raw_pooled, lambda pf, _pfl, _pz, _pk: pf)
    chunks_tta = _transform_chunks(raw_pooled, lambda pf, pfl, _pz, _pk: 0.5 * (pf + pfl))

    print(f"\n=== ESPERIMENTO 1 (OOF su {len(raw_pooled)} video di train/, val/ intoccato) ===")
    print("\n--- 1. Baseline Full ---")
    for thr in (0.40, 0.45, 0.50, 0.55):
        print(_row(f"Full @{thr:.2f}", _metrics(evaluate_pooled(chunks_full, gt, thr))))

    print("\n--- 2. Causal Flip-TTA ---")
    for thr in (0.40, 0.45, 0.50, 0.55):
        print(_row(f"TTA  @{thr:.2f}", _metrics(evaluate_pooled(chunks_tta, gt, thr))))

    print(f"\n--- 3. Flip-TTA + Motion-Zoom 2x (zoom_gate={args.zoom_gate:.1f}) ---")
    single_candidates: list[tuple[tuple[float, float], str, Chunks, float]] = []
    for thr in (0.40, 0.45, 0.50, 0.55):
        m_tta = _metrics(evaluate_pooled(chunks_tta, gt, thr))
        d_tta = float(m_tta["delay_abs_mean"]) if m_tta["delay_abs_mean"] is not None else 99.0
        single_candidates.append(((float(m_tta["f1"]), -d_tta), "Flip-TTA", chunks_tta, thr))

    variants: list[tuple[str, Chunks]] = []
    for wz in (0.15, 0.25, 0.35):
        ch_w = _transform_chunks(
            raw_pooled,
            lambda pf, pfl, pz, pk, _wz=wz: (
                (1.0 - _wz) * 0.5 * (pf + pfl) + _wz * pz if pk >= args.zoom_gate else 0.5 * (pf + pfl)
            ),
        )
        variants.append((f"TTA+Z({wz:.2f})", ch_w))
    ch_boost = _transform_chunks(
        raw_pooled,
        lambda pf, pfl, pz, pk: (
            max(0.5 * (pf + pfl), 0.25 * (pf + pfl) + 0.5 * pz)
            if pk >= args.zoom_gate
            else 0.5 * (pf + pfl)
        ),
    )
    variants.append(("TTA+Z(boost)", ch_boost))

    grid_rows: list[dict[str, Any]] = []
    for label, ch in variants:
        for thr in (0.45, 0.50):
            m = _metrics(evaluate_pooled(ch, gt, thr))
            print(_row(f"{label} @{thr:.2f}", m))
            d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
            single_candidates.append(((float(m["f1"]), -d_val), label, ch, thr))
            grid_rows.append({"variant": label, "threshold": thr, "metrics": m})

    _, best_single_lbl, best_single_ch, best_single_thr = max(single_candidates, key=lambda x: x[0])
    best_single_summary = _detailed_summary(
        f"Miglior singolo ({best_single_lbl})", best_single_ch, gt, fold_of, args.folds, best_single_thr, args.bootstrap
    )

    pair_report: dict[str, Any] | None = None
    if args.pair_dir is not None:
        chunks_b, _ = load_oof_json_chunks(args.pair_dir, folds=args.folds)
        common = sorted(set(raw_pooled) & set(chunks_b))
        gt_p = {s: gt[s] for s in common}
        ch_b = {s: chunks_b[s] for s in common}

        print(f"\n--- 4. Coppia con {args.pair_dir.name} ({len(common)} video) ---")
        best_pair_cand: tuple[tuple[float, float], str, Chunks, float] | None = None
        pair_sources = [
            ("Full", {s: chunks_full[s] for s in common}),
            ("Flip-TTA", {s: chunks_tta[s] for s in common}),
            (best_single_lbl, {s: best_single_ch[s] for s in common}),
        ]
        pair_rows: list[dict[str, Any]] = []
        for src_lbl, ch_a in pair_sources:
            for wa, wb in ((0.7, 0.3), (0.6, 0.4)):
                blended = _blend_chunks_multi([ch_a, ch_b], [wa, wb])
                for thr in (0.40, 0.45, 0.50):
                    m = _metrics(evaluate_pooled(blended, gt_p, thr))
                    tag = f"{src_lbl} {int(wa*10)}/{int(wb*10)} @{thr:.2f}"
                    print(_row(tag, m))
                    pair_rows.append({"source": src_lbl, "weights": [wa, wb], "threshold": thr, "metrics": m})
                    d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
                    cand = ((float(m["f1"]), -d_val), tag, blended, thr)
                    if best_pair_cand is None or cand[0] > best_pair_cand[0]:
                        best_pair_cand = cand
        assert best_pair_cand is not None
        best_pair_summary = _detailed_summary(
            f"Miglior coppia ({best_pair_cand[1]})",
            best_pair_cand[2], gt_p, fold_of, args.folds, best_pair_cand[3], args.bootstrap,
        )
        pair_report = {"pair_dir": str(args.pair_dir), "rows": pair_rows, "best": best_pair_summary}

    report_fp = args.cv_dir / "tta_zoom_report.json"
    report_fp.write_text(
        json.dumps(
            {
                "n_videos": len(raw_pooled),
                "zoom_frac": args.zoom_frac,
                "min_motion": args.min_motion,
                "zoom_gate": args.zoom_gate,
                "variants": grid_rows,
                "best_single": {"label": best_single_lbl, **best_single_summary},
                "pair": pair_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nReport salvato in: {report_fp}")


if __name__ == "__main__":
    main()
