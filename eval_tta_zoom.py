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
from src.tta_zoom import (
    combine_tta_zoom_prob,
    compute_chunk_luma_chroma,
    is_low_light_or_ir_chunk,
    predict_chunk_tta_zoom,
)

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


def _find_cached_npy(stem: str, cache_dir: Path | None) -> Path | None:
    """Cerca `<stem>.npy` in `cache_dir` o in una sua sottocartella diretta (priorita' fps5_s*)."""
    if cache_dir is None or not cache_dir.is_dir():
        return None
    direct = cache_dir / f"{stem}.npy"
    if direct.is_file():
        return direct
    subdirs = [p for p in cache_dir.iterdir() if p.is_dir()]
    subdirs.sort(key=lambda p: (0 if p.name.startswith(f"fps{int(config.TARGET_FPS)}_s") else 1, p.name))
    for sd in subdirs:
        cand = sd / f"{stem}.npy"
        if cand.is_file():
            return cand
    return None


def _compute_video_chunk_scene_stats(
    rec: Any,
    chunk_rows: Sequence[Sequence[float]],
    npy_path: Path | None,
    target_fps: float = config.TARGET_FPS,
    clip_len: int = config.CLIP_LEN,
) -> list[list[float]]:
    """Calcola `[mean_luma, mean_chroma]` per ogni chunk `(t0, t1, ...)` senza ri-eseguire VideoMAE."""
    if not chunk_rows:
        return []

    if npy_path is not None and npy_path.is_file():
        arr = np.load(npy_path, mmap_mode="r")
        out: list[list[float]] = []
        n_frames = len(arr)
        for row in chunk_rows:
            t0 = float(row[0])
            start = max(0, int(round(t0 * float(target_fps))))
            sl = arr[start : start + int(clip_len)]
            if len(sl) == 0:
                sl = arr[max(0, n_frames - 1) :]
            luma, chroma = compute_chunk_luma_chroma([sl[i] for i in range(len(sl))])
            out.append([round(luma, 3), round(chroma, 3)])
        return out

    cap = cv2.VideoCapture(str(rec.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {rec.video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = float(getattr(rec, "fps", 30.0) or 30.0)

    samples: list[tuple[float, float, float]] = []
    next_sample_t = 0.0
    frame_idx = 0
    try:
        while True:
            if not cap.grab():
                break
            ts = frame_idx / fps
            frame_idx += 1
            frame_bgr = None
            while ts + 1e-6 >= next_sample_t:
                if frame_bgr is None:
                    ok, frame_bgr = cap.retrieve()
                    if not ok or frame_bgr is None:
                        break
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                luma, chroma = compute_chunk_luma_chroma([rgb])
                samples.append((ts, luma, chroma))
                next_sample_t += 1.0 / float(target_fps)
    finally:
        cap.release()

    if not samples:
        return [[128.0, 0.0] for _ in chunk_rows]

    out = []
    for row in chunk_rows:
        t0, t1 = float(row[0]), float(row[1])
        in_win = [s for s in samples if (t0 - 1e-3) <= s[0] <= (t1 + 1e-3)]
        if in_win:
            luma = float(np.mean([s[1] for s in in_win]))
            chroma = float(np.mean([s[2] for s in in_win]))
        else:
            mid = 0.5 * (t0 + t1)
            nearest = min(samples, key=lambda s: abs(s[0] - mid))
            luma, chroma = nearest[1], nearest[2]
        out.append([round(luma, 3), round(chroma, 3)])
    return out


def _load_or_compute_scene_stats(
    raw_pooled: RawChunks,
    records: Sequence[Any],
    cache_json_path: Path,
    npy_cache_dir: Path | None,
    recompute: bool = False,
) -> dict[str, list[list[float]]]:
    """Carica o calcola `[mean_luma, mean_chroma]` per ogni chunk dei video in `raw_pooled`."""
    stats: dict[str, list[list[float]]] = {}
    if cache_json_path.is_file() and not recompute:
        try:
            loaded = json.loads(cache_json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                stats = loaded
        except Exception:
            stats = {}

    missing = [
        stem
        for stem, rows in sorted(raw_pooled.items())
        if stem not in stats or len(stats[stem]) != len(rows)
    ]
    if not missing:
        print(f"[SceneStats] Riuso cache {cache_json_path} ({len(raw_pooled)} video).")
        return {s: stats[s] for s in raw_pooled}

    rec_by_stem = {r.stem: r for r in records}
    n_npy = 0
    print(f"[SceneStats] Calcolo luma/chroma per {len(missing)} video (cache_dir={npy_cache_dir})...")
    for idx, stem in enumerate(missing, 1):
        rec = rec_by_stem[stem]
        npy_path = _find_cached_npy(stem, npy_cache_dir)
        if npy_path is not None:
            n_npy += 1
        stats[stem] = _compute_video_chunk_scene_stats(rec, raw_pooled[stem], npy_path)
        if idx % 100 == 0 or idx == len(missing):
            print(f"    calcolati {idx}/{len(missing)} video (da cache .npy: {n_npy})...")

    cache_json_path.parent.mkdir(parents=True, exist_ok=True)
    cache_json_path.write_text(json.dumps(stats), encoding="utf-8")
    print(f"[SceneStats] Cache salvata in {cache_json_path}.")
    return {s: stats[s] for s in raw_pooled}


def _gate_label(luma_gate: float, chroma_gate: float, night_skip_tta: bool) -> str:
    if luma_gate <= 0.0 and chroma_gate <= 0.0:
        return "no-gate"
    parts: list[str] = []
    if luma_gate > 0.0:
        parts.append(f"L<{int(luma_gate) if luma_gate.is_integer() else luma_gate}")
    if chroma_gate > 0.0:
        parts.append(f"C<{chroma_gate:g}")
    suffix = "+noTTA" if night_skip_tta else ""
    return ",".join(parts) + suffix


def _transform_chunks_gated(
    raw: RawChunks,
    scene_stats: dict[str, list[list[float]]],
    zoom_weight: float,
    zoom_gate: float,
    luma_gate: float,
    chroma_gate: float,
    night_skip_tta: bool,
) -> Chunks:
    out: Chunks = {}
    for stem, rows in raw.items():
        st_rows = scene_stats[stem]
        ch: list[tuple[float, float, float]] = []
        for c, (luma, chroma) in zip(rows, st_rows):
            p = combine_tta_zoom_prob(
                c[2],
                c[3],
                c[4],
                c[5],
                zoom_weight=zoom_weight,
                zoom_gate=zoom_gate,
                mean_luma=luma,
                luma_gate=luma_gate,
                mean_chroma=chroma,
                chroma_gate=chroma_gate,
                night_skip_tta=night_skip_tta,
            )
            ch.append((float(c[0]), float(c[1]), float(p)))
        out[stem] = ch
    return out


def _row_day_night(tag: str, evals: list[Any]) -> str:
    m = _metrics(evals)
    by_ev = ev.group_breakdown(evals, "event_type", t_max=10.0, m_target=2.0)
    by_tod = ev.group_breakdown(evals, "time_of_day", t_max=10.0, m_target=2.0)
    st_r = float(by_ev.get("static dumping", {}).get("recall", 0.0))
    dy_r = float(by_ev.get("dynamic dumping", {}).get("recall", 0.0))
    day_f1 = float(by_tod.get("day", {}).get("f1", 0.0))
    night_f1 = float(by_tod.get("night", {}).get("f1", 0.0))
    sc = m.get("status_counts", {})
    e = int(sc.get("mislocalized_early", 0))
    fa = int(sc.get("false_alarm", 0))
    ms = int(sc.get("missed", 0))
    d = m.get("delay_abs_mean")
    d_str = f"{float(d):.2f}s" if d is not None else "N/A  "
    return (
        f"  {tag:<26} | F1={m['f1']:.4f} | P={m['precision']:.3f} R={m['recall']:.3f} | D={d_str:<5} "
        f"| stR={st_r:.3f} dyR={dy_r:.3f} | day={day_f1:.3f} night={night_f1:.3f} | e={e:<2} fa={fa:<2} m={ms}"
    )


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
    p.add_argument(
        "--pair-dirs",
        type=Path,
        nargs="+",
        default=None,
        help="Una o piu' cartelle CV per valutazione coppie (es. r2plus1d_v3_ema r2plus1d_v3_kd)",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cartella cache frame .npy (es. /content/cache_local) per velocizzare luma/chroma",
    )
    p.add_argument("--skip-luma-eval", action="store_true", help="Salta sezione 5 Luminance/IR-Gated")
    p.add_argument(
        "--zoom-weight-gate",
        type=float,
        default=0.25,
        help="Peso zoom usato nella sezione 5 Luminance/IR-Gated",
    )
    p.add_argument(
        "--fp16",
        action="store_true",
        help="Carica i checkpoint fold in float16 su CUDA durante l'estrazione TTA+Zoom",
    )
    p.add_argument(
        "--pair-weights-a",
        type=float,
        nargs="+",
        default=[0.6],
        help="Pesi del modello A (gated) nella sezione 5b, es. 0.5 0.4",
    )
    p.add_argument(
        "--pair-thresholds",
        type=float,
        nargs="+",
        default=[0.45, 0.40],
        help="Soglie valutate nella sezione 5b, es. 0.50 0.45",
    )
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
            model, meta = load_checkpoint(ckpt, device=device, half=args.fp16)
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

    pair_dirs: list[Path] = []
    seen_pdirs: set[str] = set()
    for cand_dir in ([args.pair_dir] if args.pair_dir is not None else []) + (list(args.pair_dirs) if args.pair_dirs else []):
        key = str(cand_dir)
        if key not in seen_pdirs:
            seen_pdirs.add(key)
            pair_dirs.append(cand_dir)

    pair_report: dict[str, Any] | None = None
    primary_pair_dir = pair_dirs[0] if pair_dirs else None
    if primary_pair_dir is not None:
        chunks_b, _ = load_oof_json_chunks(primary_pair_dir, folds=args.folds)
        common = sorted(set(raw_pooled) & set(chunks_b))
        gt_p = {s: gt[s] for s in common}
        ch_b = {s: chunks_b[s] for s in common}

        print(f"\n--- 4. Coppia con {primary_pair_dir.name} ({len(common)} video) ---")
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
        pair_report = {"pair_dir": str(primary_pair_dir), "rows": pair_rows, "best": best_pair_summary}

    luma_gated_report: dict[str, Any] | None = None
    if not args.skip_luma_eval:
        print(
            f"\n=== 5. LUMINANCE/IR-GATED MOTION-ZOOM 2x "
            f"(w={args.zoom_weight_gate:.2f}, zoom_gate={args.zoom_gate:.1f}, val/ intoccato) ==="
        )
        stats_cache_fp = args.cv_dir.parent / "chunk_scene_stats_train.json"
        scene_stats = _load_or_compute_scene_stats(
            raw_pooled, records, stats_cache_fp, args.cache_dir, recompute=args.recompute
        )
        gate_configs: list[tuple[float, float, bool]] = [
            (0.0, 0.0, False),
            (65.0, 0.0, False),
            (65.0, 0.0, True),
            (75.0, 0.0, False),
            (75.0, 0.0, True),
            (0.0, 3.0, False),
            (0.0, 3.0, True),
            (65.0, 3.0, False),
            (65.0, 3.0, True),
            (75.0, 3.5, False),
            (75.0, 3.5, True),
        ]

        day_total = 0
        night_total = 0
        for stem, st_rows in scene_stats.items():
            is_night = str(gt[stem].get("metadata", {}).get("time_of_day", "day")).lower() == "night"
            if is_night:
                night_total += len(st_rows)
            else:
                day_total += len(st_rows)
        cov_parts: list[str] = []
        for lg, cg, skip_tta in gate_configs:
            if skip_tta or (lg <= 0.0 and cg <= 0.0):
                continue
            d_hit = 0
            n_hit = 0
            for stem, st_rows in scene_stats.items():
                is_night = str(gt[stem].get("metadata", {}).get("time_of_day", "day")).lower() == "night"
                hits = sum(
                    1
                    for luma, chroma in st_rows
                    if is_low_light_or_ir_chunk(luma, chroma, luma_gate=lg, chroma_gate=cg)
                )
                if is_night:
                    n_hit += hits
                else:
                    d_hit += hits
            cov_parts.append(
                f"{_gate_label(lg, cg, False)}: night={n_hit}/{night_total} ({100.0 * n_hit / max(1, night_total):.1f}%) "
                f"day={d_hit}/{day_total} ({100.0 * d_hit / max(1, day_total):.1f}%)"
            )
        print(f"Copertura chunk train/ ({day_total} day, {night_total} night):")
        print("  " + " | ".join(cov_parts))

        gated_chunks_by_cfg: dict[tuple[float, float, bool], Chunks] = {}
        print("\n--- 5a. Singolo Modello Luminance/IR-Gated ---")
        single_gate_rows: list[dict[str, Any]] = []
        best_single_gated: tuple[tuple[float, float], str, Chunks, float] | None = None
        for cfg_key in gate_configs:
            lg, cg, skip_tta = cfg_key
            lbl = _gate_label(lg, cg, skip_tta)
            ch_g = _transform_chunks_gated(
                raw_pooled,
                scene_stats,
                zoom_weight=args.zoom_weight_gate,
                zoom_gate=args.zoom_gate,
                luma_gate=lg,
                chroma_gate=cg,
                night_skip_tta=skip_tta,
            )
            gated_chunks_by_cfg[cfg_key] = ch_g
            for thr in (0.45, 0.50):
                evals = evaluate_pooled(ch_g, gt, thr)
                tag = f"{lbl} @{thr:.2f}"
                print(_row_day_night(tag, evals))
                m = _metrics(evals)
                by_tod = ev.group_breakdown(evals, "time_of_day", t_max=10.0, m_target=2.0)
                single_gate_rows.append(
                    {
                        "gate": lbl,
                        "luma_gate": lg,
                        "chroma_gate": cg,
                        "night_skip_tta": skip_tta,
                        "threshold": thr,
                        "f1": float(m["f1"]),
                        "day_f1": float(by_tod.get("day", {}).get("f1", 0.0)),
                        "night_f1": float(by_tod.get("night", {}).get("f1", 0.0)),
                        "metrics": m,
                    }
                )
                if lg > 0.0 or cg > 0.0:
                    d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
                    cand = ((float(m["f1"]), -d_val), lbl, ch_g, thr)
                    if best_single_gated is None or cand[0] > best_single_gated[0]:
                        best_single_gated = cand

        best_single_gated_summary = None
        if best_single_gated is not None:
            best_single_gated_summary = _detailed_summary(
                f"Miglior singolo gated ({best_single_gated[1]})",
                best_single_gated[2],
                gt,
                fold_of,
                args.folds,
                best_single_gated[3],
                args.bootstrap,
            )

        pair_gated_reports: list[dict[str, Any]] = []
        for pdir in pair_dirs:
            chunks_pb, _ = load_oof_json_chunks(pdir, folds=args.folds)
            common_p = sorted(set(raw_pooled) & set(chunks_pb))
            gt_pp = {s: gt[s] for s in common_p}
            ch_pb = {s: chunks_pb[s] for s in common_p}
            print(f"\n--- 5b. Coppia Gated + {pdir.name} ({len(common_p)} video) ---")
            p_rows: list[dict[str, Any]] = []
            best_pair_gated: tuple[tuple[float, float], str, Chunks, float] | None = None
            multi_w = len(args.pair_weights_a) > 1
            for wa_raw in args.pair_weights_a:
                wa = float(wa_raw)
                wb = 1.0 - wa
                w_lbl = f"{int(round(wa * 10))}/{int(round(wb * 10))} "
                for cfg_key in gate_configs:
                    lg, cg, skip_tta = cfg_key
                    lbl = _gate_label(lg, cg, skip_tta)
                    ch_pa = {s: gated_chunks_by_cfg[cfg_key][s] for s in common_p}
                    blended = _blend_chunks_multi([ch_pa, ch_pb], [wa, wb])
                    for thr in args.pair_thresholds:
                        evals = evaluate_pooled(blended, gt_pp, thr)
                        full_lbl = f"{w_lbl}{lbl}" if multi_w else lbl
                        tag = f"{full_lbl} @{thr:.2f}"
                        print(_row_day_night(tag, evals))
                        m = _metrics(evals)
                        by_tod = ev.group_breakdown(evals, "time_of_day", t_max=10.0, m_target=2.0)
                        p_rows.append(
                            {
                                "gate": lbl,
                                "weights": [wa, wb],
                                "luma_gate": lg,
                                "chroma_gate": cg,
                                "night_skip_tta": skip_tta,
                                "threshold": thr,
                                "f1": float(m["f1"]),
                                "day_f1": float(by_tod.get("day", {}).get("f1", 0.0)),
                                "night_f1": float(by_tod.get("night", {}).get("f1", 0.0)),
                                "metrics": m,
                            }
                        )
                        if lg > 0.0 or cg > 0.0:
                            d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
                            cand = ((float(m["f1"]), -d_val), full_lbl, blended, thr)
                            if best_pair_gated is None or cand[0] > best_pair_gated[0]:
                                best_pair_gated = cand
            best_pg_summary = None
            if best_pair_gated is not None:
                best_pg_summary = _detailed_summary(
                    f"Miglior coppia gated {pdir.name} ({best_pair_gated[1]})",
                    best_pair_gated[2],
                    gt_pp,
                    fold_of,
                    args.folds,
                    best_pair_gated[3],
                    args.bootstrap,
                )
            pair_gated_reports.append(
                {
                    "pair_dir": str(pdir),
                    "rows": p_rows,
                    "best": best_pg_summary,
                }
            )

        luma_gated_report = {
            "zoom_weight": args.zoom_weight_gate,
            "zoom_gate": args.zoom_gate,
            "single_rows": single_gate_rows,
            "best_single": best_single_gated_summary,
            "pairs": pair_gated_reports,
        }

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
                "luma_gated": luma_gated_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nReport salvato in: {report_fp}")


if __name__ == "__main__":
    main()
