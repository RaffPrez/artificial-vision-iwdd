"""Strada 1 (zero ri-training, val/ intoccato):
Valuta chunk sovrapposti (stride=1.6s) + persistenza k=2 / smoothing causale
sui checkpoint OOF di E19 (V-JEPA 2 v4 [TTA+Zoom] + VideoMAE-v4 [Full]).

Uso (Colab):
    python -u eval_overlap_oof.py --run-folds 0 --fp16
    python -u eval_overlap_oof.py --run-folds 0 1 2 3 4 --fp16
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

import config
import eval as ev
from run_cv import _metrics, make_stratified_folds
from src.dataset import load_video_records
from src.model import load_checkpoint, logits_to_dump_prob
from src.postprocess import OnlineDumpingPostprocessor
from src.tta_zoom import combine_tta_zoom_prob, predict_chunk_tta_zoom

RawChunks = dict[str, list[list[float]]]
Chunks = dict[str, list[tuple[float, float, float]]]


def _prepare_video_cfg(meta: dict[str, Any], stride_sec: float | None) -> tuple[int, float, int, int, torch.Tensor, torch.Tensor]:
    """Estrae parametri di campionamento chunk dal metadata del checkpoint."""
    cfg = meta.get("config", {})
    clip_len = int(cfg.get("clip_len", config.CLIP_LEN))
    target_fps = float(cfg.get("target_fps", config.TARGET_FPS))
    img_size = int(cfg.get("img_size", meta.get("img_size", config.IMG_SIZE)))
    eff_stride = float(cfg.get("stride_sec", config.STRIDE_SEC)) if stride_sec is None else float(stride_sec)
    stride_steps = max(1, int(round(eff_stride * target_fps)))
    mean_t = torch.tensor(meta.get("mean", cfg.get("mean", config.MEAN)), dtype=torch.float32).view(3, 1, 1, 1)
    std_t = torch.tensor(meta.get("std", cfg.get("std", config.STD)), dtype=torch.float32).view(3, 1, 1, 1)
    return clip_len, target_fps, img_size, stride_steps, mean_t, std_t


def extract_overlapping_tta_zoom_for_video(
    video_path: Path,
    model: torch.nn.Module,
    meta: dict[str, Any],
    device: torch.device,
    stride_sec: float = 1.6,
    zoom_frac: float = 0.55,
    min_motion: float = 5.0,
) -> list[list[float]]:
    """Estrae `[t0, t1, p_full, p_flip, p_zoom, motion_peak]` con stride personalizzato."""
    clip_len, target_fps, img_size, stride_steps, mean_t, std_t = _prepare_video_cfg(meta, stride_sec)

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
                        model,
                        list(orig_buf),
                        img_size,
                        mean_t,
                        std_t,
                        device,
                        zoom_frac=zoom_frac,
                        min_motion=min_motion,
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
            model,
            frames,
            img_size,
            mean_t,
            std_t,
            device,
            zoom_frac=zoom_frac,
            min_motion=min_motion,
        )
        out.append([t0, t1, pf, pfl, pz, peak])

    return out


def _score_full_clip(
    model: torch.nn.Module,
    frames_rgb: list[np.ndarray],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
) -> float:
    """Esegue un forward singolo su `(1, 3, T, H, W)` allineando dtype al modello."""
    arr = np.stack(frames_rgb, axis=0)  # (T, H, W, 3)
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous().float().div_(255.0)
    tensor = (tensor - mean_t) / std_t
    batch = tensor.unsqueeze(0).to(device, non_blocking=(device.type == "cuda"))

    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.is_floating_point() and batch.dtype != first_param.dtype:
        batch = batch.to(dtype=first_param.dtype)

    use_amp = device.type == "cuda"
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        prob = logits_to_dump_prob(model(batch)).detach().cpu().item()
    return float(prob)


def extract_overlapping_full_for_video(
    video_path: Path,
    model: torch.nn.Module,
    meta: dict[str, Any],
    device: torch.device,
    stride_sec: float = 1.6,
) -> list[list[float]]:
    """Estrae `[t0, t1, p_full]` con stride personalizzato (singolo forward causale)."""
    clip_len, target_fps, img_size, stride_steps, mean_t, std_t = _prepare_video_cfg(meta, stride_sec)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = 30.0

    frame_buf: deque[np.ndarray] = deque(maxlen=clip_len)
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
                rgb_resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
                frame_buf.append(rgb_resized)
                time_buf.append(ts)
                samples_since_eval += 1
                next_sample_t += 1.0 / target_fps

                if len(time_buf) == clip_len and samples_since_eval >= stride_steps:
                    t0 = float(time_buf[0])
                    t1 = float(max(t0 + clip_len / target_fps, ts))
                    prob = _score_full_clip(model, list(frame_buf), mean_t, std_t, device)
                    out.append([t0, t1, prob])
                    samples_since_eval = 0
    finally:
        cap.release()

    if len(time_buf) > 0 and (len(out) == 0 or samples_since_eval >= max(1, clip_len // 3)):
        frames = list(frame_buf)
        while len(frames) < clip_len:
            frames.append(frames[-1])
        t0 = float(time_buf[0])
        t1 = float(last_timestamp)
        prob = _score_full_clip(model, frames, mean_t, std_t, device)
        out.append([t0, t1, prob])

    return out


def evaluate_chunks_postproc(
    chunks: Chunks,
    gt: dict[str, Any],
    threshold: float,
    persistence_k: int = 1,
    smooth_prev: bool = False,
    onset_rule: str = config.ONSET_RULE,
) -> list[ev.VideoEval]:
    """Applica il postprocessore causale e valuta i video contro `gt` usando eval.py ufficiale."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        stems: list[str] = []
        for stem in sorted(chunks):
            if stem not in gt:
                continue
            pp = OnlineDumpingPostprocessor(
                threshold=threshold,
                persistence_k=persistence_k,
                smooth_prev=smooth_prev,
                onset_rule=onset_rule,
            )
            for t0, t1, p in chunks[stem]:
                pp.update(float(p), t_start=float(t0), t_end=float(t1))
            with (tmp_dir / f"{stem}.txt").open("w", encoding="utf-8") as f:
                if pp.onset is not None:
                    f.write(str(pp.onset))
            stems.append(stem)
        return [
            ev.evaluate_video(stem, gt[stem], str(tmp_dir), delta_t=5.0, t_max=10.0)
            for stem in stems
        ]


def blend_overlapping_pair(
    chunks_a: Chunks,
    chunks_b: Chunks,
    wa: float,
    wb: float,
) -> Chunks:
    """Allinea per indice due dizionari di chunk e ne calcola la media pesata normalizzata."""
    tot = float(wa) + float(wb)
    if tot <= 0.0:
        raise ValueError("La somma dei pesi wa + wb deve essere > 0.")
    na = float(wa) / tot
    nb = float(wb) / tot

    common = sorted(set(chunks_a) & set(chunks_b))
    out: Chunks = {}
    for stem in common:
        ra = chunks_a[stem]
        rb = chunks_b[stem]
        n = min(len(ra), len(rb))
        out[stem] = [
            (float(ra[i][0]), float(ra[i][1]), na * float(ra[i][2]) + nb * float(rb[i][2]))
            for i in range(n)
        ]
    return out


def _combine_raw_a(raw: RawChunks, zoom_weight: float, zoom_gate: float) -> Chunks:
    return {
        stem: [
            (
                float(r[0]),
                float(r[1]),
                combine_tta_zoom_prob(
                    r[2], r[3], r[4], r[5], zoom_weight=zoom_weight, zoom_gate=zoom_gate
                ),
            )
            for r in rows
        ]
        for stem, rows in raw.items()
    }


def _raw_b_to_chunks(raw: RawChunks) -> Chunks:
    return {
        stem: [(float(r[0]), float(r[1]), float(r[2])) for r in rows]
        for stem, rows in raw.items()
    }


def _load_or_extract_fold(
    cache_fp: Path,
    ckpt_path: Path,
    fold_recs: list[Any],
    device: torch.device,
    half: bool,
    recompute: bool,
    extractor_fn: Any,
    label: str,
) -> RawChunks:
    if cache_fp.is_file() and not recompute:
        data = json.loads(cache_fp.read_text(encoding="utf-8"))
        print(f"  [{label}] riuso cache {cache_fp.name} ({len(data)} video).")
        return data

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint mancante: {ckpt_path}")

    print(f"  [{label}] estraggo da {ckpt_path.name} su {len(fold_recs)} video...")
    model, meta = load_checkpoint(ckpt_path, device=device, half=half)
    model.eval()
    data: RawChunks = {}
    try:
        for idx, rec in enumerate(fold_recs, 1):
            data[rec.stem] = extractor_fn(rec.video_path, model, meta, device)
            if idx % 20 == 0 or idx == len(fold_recs):
                print(f"    elaborati {idx}/{len(fold_recs)} video...")
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cache_fp.parent.mkdir(parents=True, exist_ok=True)
    cache_fp.write_text(json.dumps(data), encoding="utf-8")
    return data


def _eval_and_print_grid(
    title: str,
    chunks: Chunks,
    gt: dict[str, Any],
    row_fn: Any,
    configs: list[tuple[str, int, bool, str, tuple[float, ...]]],
) -> list[dict[str, Any]]:
    print(f"\n=== {title} ===")
    rows: list[dict[str, Any]] = []
    for cfg_label, k_val, smooth_prev, onset_rule, thrs in configs:
        print(f"--- {cfg_label} ---")
        for thr in thrs:
            evals = evaluate_chunks_postproc(
                chunks,
                gt,
                threshold=thr,
                persistence_k=k_val,
                smooth_prev=smooth_prev,
                onset_rule=onset_rule,
            )
            tag = f"{cfg_label} @{thr:.2f}"
            print(row_fn(tag, evals))
            m = _metrics(evals)
            by_tod = ev.group_breakdown(evals, "time_of_day", t_max=10.0, m_target=2.0)
            rows.append(
                {
                    "label": cfg_label,
                    "persistence_k": k_val,
                    "smooth_prev": smooth_prev,
                    "onset_rule": onset_rule,
                    "threshold": float(thr),
                    "f1": float(m["f1"]),
                    "day_f1": float(by_tod.get("day", {}).get("f1", 0.0)),
                    "night_f1": float(by_tod.get("night", {}).get("f1", 0.0)),
                    "metrics": m,
                }
            )
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Strada 1: chunk sovrapposti (stride=1.6s) + persistenza k=2 su E19 OOF (val/ intoccato)"
    )
    p.add_argument("--dir-a", type=Path, default=Path("results_cv/vjepa2_vitl_ssv2_v4"))
    p.add_argument("--dir-b", type=Path, default=Path("results_cv/videomae_base_ssv2_v4_llrd"))
    p.add_argument("--no-pair", action="store_true", help="Salta l'estrazione del secondo modello (--dir-b)")
    p.add_argument("--out-dir", type=Path, default=Path("results_cv/overlap_e19_16s"))
    p.add_argument("--stride-sec", type=float, default=1.6)
    p.add_argument("--zoom-weight", type=float, default=0.25)
    p.add_argument("--zoom-gate", type=float, default=8.0)
    p.add_argument("--zoom-frac", type=float, default=0.55)
    p.add_argument("--min-motion", type=float, default=5.0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--run-folds", type=int, nargs="+", default=[0])
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--recompute", action="store_true")
    return p.parse_args()


def main() -> None:
    from eval_tta_zoom import _row_day_night

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    records = load_video_records(config.TRAIN_DIR)  # SOLO train/: val/ mai toccato
    folds = make_stratified_folds(records, args.folds, args.seed)
    use_pair = (not args.no_pair) and (args.dir_b is not None) and str(args.dir_b).strip() != ""

    raw_a_pooled: RawChunks = {}
    raw_b_pooled: RawChunks = {}
    base_a_pooled: RawChunks = {}
    base_b_pooled: RawChunks = {}

    for k in args.run_folds:
        print(f"\n[Overlap Fold {k}] stride={args.stride_sec:.2f}s | device={device} | fp16={args.fp16}")
        fa = _load_or_extract_fold(
            args.out_dir / f"overlap_a_fold{k}.json",
            args.dir_a / f"fold{k}.pt",
            folds[k],
            device,
            half=args.fp16,
            recompute=args.recompute,
            extractor_fn=lambda vp, m, meta, dev: extract_overlapping_tta_zoom_for_video(
                vp, m, meta, dev,
                stride_sec=args.stride_sec,
                zoom_frac=args.zoom_frac,
                min_motion=args.min_motion,
            ),
            label=f"A {args.dir_a.name} F{k}",
        )
        raw_a_pooled.update(fa)

        base_a_fp = args.dir_a / f"tta_zoom_fold{k}.json"
        if base_a_fp.is_file():
            base_a_pooled.update(json.loads(base_a_fp.read_text(encoding="utf-8")))
        else:
            base_a_pooled.update({s: rows[::2] for s, rows in fa.items()})

        if use_pair and args.dir_b is not None:
            fb = _load_or_extract_fold(
                args.out_dir / f"overlap_b_fold{k}.json",
                args.dir_b / f"fold{k}.pt",
                folds[k],
                device,
                half=args.fp16,
                recompute=args.recompute,
                extractor_fn=lambda vp, m, meta, dev: extract_overlapping_full_for_video(
                    vp, m, meta, dev, stride_sec=args.stride_sec
                ),
                label=f"B {args.dir_b.name} F{k}",
            )
            raw_b_pooled.update(fb)

            base_b_fp = args.dir_b / f"oof_fold{k}.json"
            if base_b_fp.is_file():
                base_b_pooled.update(json.loads(base_b_fp.read_text(encoding="utf-8")))
            else:
                base_b_pooled.update({s: rows[::2] for s, rows in fb.items()})

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in raw_a_pooled if s in gt_all}

    ch_a = _combine_raw_a(raw_a_pooled, args.zoom_weight, args.zoom_gate)
    ch_base_a = _combine_raw_a(base_a_pooled, args.zoom_weight, args.zoom_gate)

    overlap_grid: list[tuple[str, int, bool, str, tuple[float, ...]]] = [
        ("k=1, s=off", 1, False, "floor_end_of_detecting_chunk", (0.45, 0.50, 0.55, 0.60)),
        ("k=1, s=on", 1, True, "floor_end_of_detecting_chunk", (0.40, 0.45, 0.50, 0.55)),
        ("k=2, first", 2, False, "floor_end_of_first_chunk_in_streak", (0.35, 0.40, 0.45, 0.50, 0.55)),
        ("k=2, detect", 2, False, "floor_end_of_detecting_chunk", (0.35, 0.40, 0.45, 0.50)),
    ]
    base_grid: list[tuple[str, int, bool, str, tuple[float, ...]]] = [
        ("base3.2s k=1", 1, False, "floor_end_of_detecting_chunk", (0.45, 0.50, 0.55)),
    ]

    summary: dict[str, Any] = {
        "dir_a": str(args.dir_a),
        "dir_b": str(args.dir_b) if use_pair else None,
        "run_folds": list(args.run_folds),
        "n_videos": len(gt),
        "stride_sec": args.stride_sec,
        "zoom_weight": args.zoom_weight,
        "zoom_gate": args.zoom_gate,
        "results": {},
    }

    summary["results"]["baseline_single_a"] = _eval_and_print_grid(
        f"BASELINE 3.2s SINGLE A ({args.dir_a.name}, n={len(gt)})",
        ch_base_a, gt, _row_day_night, base_grid,
    )
    summary["results"]["overlap_single_a"] = _eval_and_print_grid(
        f"OVERLAP {args.stride_sec:.1f}s SINGLE A ({args.dir_a.name}, n={len(gt)})",
        ch_a, gt, _row_day_night, overlap_grid,
    )

    if use_pair and raw_b_pooled:
        ch_b = _raw_b_to_chunks(raw_b_pooled)
        ch_base_b = _raw_b_to_chunks(base_b_pooled)
        pair_base_55 = blend_overlapping_pair(ch_base_a, ch_base_b, 0.5, 0.5)
        pair_ov_55 = blend_overlapping_pair(ch_a, ch_b, 0.5, 0.5)
        pair_ov_64 = blend_overlapping_pair(ch_a, ch_b, 0.6, 0.4)

        summary["results"]["baseline_pair_50_50"] = _eval_and_print_grid(
            f"BASELINE 3.2s PAIR 50/50 (n={len(pair_base_55)})",
            pair_base_55, gt, _row_day_night, base_grid,
        )
        summary["results"]["overlap_pair_50_50"] = _eval_and_print_grid(
            f"OVERLAP {args.stride_sec:.1f}s PAIR 50/50 (n={len(pair_ov_55)})",
            pair_ov_55, gt, _row_day_night, overlap_grid,
        )
        summary["results"]["overlap_pair_60_40"] = _eval_and_print_grid(
            f"OVERLAP {args.stride_sec:.1f}s PAIR 60/40 (n={len(pair_ov_64)})",
            pair_ov_64, gt, _row_day_night, overlap_grid,
        )

    folds_tag = "_".join(str(k) for k in args.run_folds)
    report_fp = args.out_dir / f"report_folds_{folds_tag}.json"
    report_fp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nReport salvato in: {report_fp}")


if __name__ == "__main__":
    main()
