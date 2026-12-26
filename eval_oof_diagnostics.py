"""Diagnostica OOF su 400 video di `dataset/train/` (zero GPU per Error Analysis + Trio, val/ intoccato):
  1. Error Analysis dettagliata di E19 (50/50 VJ[Z0.25] + VM-v4 @0.50)
  2. Trio ibrido a 3 famiglie (VJ[Z0.25] + VM-v4 + R(2+1)D-KD), raw e Nested OOF Temp Scaled
  3. (Opzionale --eval-bg-gate) Diagnostica causale di cambiamento rispetto a frame_0..2 (sfondo iniziale)
     e soft-gating su E19 OOF.

Uso (Colab):
    python -u eval_oof_diagnostics.py --eval-bg-gate --cache-dir /content/cache_local
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

import config
import eval as ev
from eval_oof_dual_zoom import (
    _build_variant,
    apply_fold_temperatures,
    fit_temperature_oof,
    load_tta_zoom_raw,
)
from eval_oof_pair import load_oof_json_chunks
from run_cv import _metrics, evaluate_pooled
from src.dataset import load_video_records

Chunks = dict[str, list[tuple[float, float, float]]]


def _to_norm_small_gray(frame_rgb: np.ndarray, max_w: int = 160) -> np.ndarray:
    """Converte un frame RGB in scala di grigi normalizzata (zero-mean, unit-std) per invarianza luce."""
    h, w = frame_rgb.shape[:2]
    if w > max_w:
        sh = max(16, int(round(h * max_w / max(1, w))))
        small = cv2.resize(frame_rgb, (max_w, sh), interpolation=cv2.INTER_AREA)
    else:
        small = frame_rgb
    if small.ndim == 3:
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    else:
        gray = small.astype(np.float32)
    mean = float(gray.mean())
    std = max(float(gray.std()), 5.0)
    return (gray - mean) / std


def make_initial_bg_ref(frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
    """Riferimento causale dello sfondo iniziale sui primi min(3, N) frame."""
    if not frames_rgb:
        raise ValueError("frames_rgb non puo' essere vuoto.")
    n_ref = min(3, len(frames_rgb))
    ref_stack = [_to_norm_small_gray(frames_rgb[i]) for i in range(n_ref)]
    return np.mean(np.stack(ref_stack, axis=0), axis=0).astype(np.float32)


def compute_chunk_bg_change(
    frames_rgb: Sequence[np.ndarray],
    ref_gray_norm: np.ndarray,
) -> tuple[float, float]:
    """Misura `(mean_diff, p95_diff)` degli ultimi frame del chunk rispetto al riferimento iniziale."""
    if not frames_rgb:
        raise ValueError("frames_rgb non puo' essere vuoto.")
    n_tail = min(3, len(frames_rgb))
    tail_stack = [_to_norm_small_gray(frames_rgb[i]) for i in range(len(frames_rgb) - n_tail, len(frames_rgb))]
    tail_norm = np.mean(np.stack(tail_stack, axis=0), axis=0).astype(np.float32)
    if tail_norm.shape != ref_gray_norm.shape:
        ref_resized = cv2.resize(
            ref_gray_norm,
            (tail_norm.shape[1], tail_norm.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    else:
        ref_resized = ref_gray_norm
    diff = np.abs(tail_norm - ref_resized)
    diff = cv2.GaussianBlur(diff, (0, 0), sigmaX=2.0)
    return float(diff.mean()), float(np.percentile(diff, 95))


def blend_three(
    a: Chunks,
    b: Chunks,
    c: Chunks,
    wa: float,
    wb: float,
    wc: float,
) -> Chunks:
    """Combina chunk-per-chunk 3 modelli con pesi normalizzati."""
    tot = float(wa) + float(wb) + float(wc)
    if tot <= 0.0:
        raise ValueError("La somma dei pesi wa + wb + wc deve essere > 0.")
    na, nb, nc = float(wa) / tot, float(wb) / tot, float(wc) / tot
    common = sorted(set(a) & set(b) & set(c))
    out: Chunks = {}
    for stem in common:
        ra, rb, rc = a[stem], b[stem], c[stem]
        n = min(len(ra), len(rb), len(rc))
        out[stem] = [
            (
                float(ra[i][0]),
                float(ra[i][1]),
                na * float(ra[i][2]) + nb * float(rb[i][2]) + nc * float(rc[i][2]),
            )
            for i in range(n)
        ]
    return out


def _duration_bucket(dur: float) -> str:
    if dur < 12.0:
        return "<12s"
    if dur <= 25.0:
        return "12-25s"
    return ">25s"


def _onset_bucket(g: float) -> str:
    if g < 5.0:
        return "g<5s"
    if g <= 15.0:
        return "5-15s"
    return ">15s"


def _first_trigger_idx(rows: Sequence[tuple[float, float, float]], thr: float) -> int | None:
    for i, (_t0, _t1, p) in enumerate(rows):
        if float(p) >= thr:
            return i
    return None


def analyze_e19_errors(
    chunks_vj: Chunks,
    chunks_vm: Chunks,
    gt: dict[str, Any],
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Analisi dettagliata degli errori di E19 (50/50) sui video OOF."""
    common = sorted(set(chunks_vj) & set(chunks_vm) & set(gt))
    sub_vj = {s: chunks_vj[s] for s in common}
    sub_vm = {s: chunks_vm[s] for s in common}
    e19 = {
        s: [
            (
                float(sub_vj[s][i][0]),
                float(sub_vj[s][i][1]),
                0.5 * float(sub_vj[s][i][2]) + 0.5 * float(sub_vm[s][i][2]),
            )
            for i in range(min(len(sub_vj[s]), len(sub_vm[s])))
        ]
        for s in common
    }

    evals_e19 = {e.stem: e for e in evaluate_pooled(e19, gt, threshold)}
    evals_vj = {e.stem: e for e in evaluate_pooled(sub_vj, gt, threshold)}
    evals_vm = {e.stem: e for e in evaluate_pooled(sub_vm, gt, threshold)}

    def _bucket_key(status: str) -> str:
        if status.startswith("tp_"):
            return "tp"
        if status == "mislocalized_early":
            return "early"
        if status == "mislocalized_late":
            return "late"
        if status == "false_alarm":
            return "fa"
        return status

    by_event: dict[str, Counter[str]] = {}
    by_tod: dict[str, Counter[str]] = {}
    by_dur: dict[str, Counter[str]] = {}
    by_onset: dict[str, Counter[str]] = {}

    missed_caught = Counter()
    missed_prob_bins = Counter()
    fa_agreement = Counter()
    early_agreement = Counter()

    early_cases: list[dict[str, Any]] = []
    fa_cases: list[dict[str, Any]] = []
    missed_cases: list[dict[str, Any]] = []

    for s in common:
        ev_e = evals_e19[s]
        ev_j = evals_vj[s]
        ev_m = evals_vm[s]
        info = gt[s]
        md = info.get("metadata", {}) or {}
        dur = float(md.get("duration", 0.0))
        b_status = _bucket_key(ev_e.status)

        by_event.setdefault(ev_e.event_type, Counter())[b_status] += 1
        by_tod.setdefault(ev_e.time_of_day, Counter())[b_status] += 1
        by_dur.setdefault(_duration_bucket(dur), Counter())[b_status] += 1
        if ev_e.gt_positive:
            by_onset.setdefault(_onset_bucket(float(ev_e.gt_timestamp)), Counter())[b_status] += 1

        if b_status == "missed":
            j_ok = ev_j.status.startswith("tp_")
            m_ok = ev_m.status.startswith("tp_")
            if j_ok and m_ok:
                missed_caught["both_tp"] += 1
            elif j_ok:
                missed_caught["vj_only_tp"] += 1
            elif m_ok:
                missed_caught["vm_only_tp"] += 1
            else:
                missed_caught["neither_tp"] += 1

            max_e = max((float(r[2]) for r in e19[s]), default=0.0)
            max_j = max((float(r[2]) for r in sub_vj[s]), default=0.0)
            max_m = max((float(r[2]) for r in sub_vm[s]), default=0.0)
            if max_e < 0.30:
                missed_prob_bins["<0.30"] += 1
            elif max_e < 0.40:
                missed_prob_bins["0.30-0.40"] += 1
            else:
                missed_prob_bins["0.40-0.50"] += 1
            missed_cases.append(
                {
                    "stem": s,
                    "event_type": ev_e.event_type,
                    "tod": ev_e.time_of_day,
                    "g": int(ev_e.gt_timestamp),
                    "max_p_e19": round(max_e, 3),
                    "max_p_vj": round(max_j, 3),
                    "max_p_vm": round(max_m, 3),
                }
            )
        elif b_status in ("fa", "early"):
            idx = _first_trigger_idx(e19[s], threshold)
            pj = float(sub_vj[s][idx][2]) if idx is not None else 0.0
            pm = float(sub_vm[s][idx][2]) if idx is not None else 0.0
            both = pj >= threshold and pm >= threshold
            lbl = "both" if both else ("vj_pushed" if pj >= pm else "vm_pushed")
            if b_status == "fa":
                fa_agreement[lbl] += 1
                fa_cases.append(
                    {
                        "stem": s,
                        "event_type": ev_e.event_type,
                        "tod": ev_e.time_of_day,
                        "g": int(ev_e.gt_timestamp),
                        "pred": ev_e.pred_timestamp,
                        "p_vj": round(pj, 3),
                        "p_vm": round(pm, 3),
                    }
                )
            else:
                early_agreement[lbl] += 1
                early_cases.append(
                    {
                        "stem": s,
                        "event_type": ev_e.event_type,
                        "tod": ev_e.time_of_day,
                        "g": int(ev_e.gt_timestamp),
                        "pred": ev_e.pred_timestamp,
                        "p_vj": round(pj, 3),
                        "p_vm": round(pm, 3),
                    }
                )

    missed_cases.sort(key=lambda r: r["max_p_e19"], reverse=True)
    return {
        "n_videos": len(common),
        "threshold": float(threshold),
        "overall": _metrics(list(evals_e19.values())),
        "by_event": {k: dict(v) for k, v in sorted(by_event.items())},
        "by_tod": {k: dict(v) for k, v in sorted(by_tod.items())},
        "by_duration": {k: dict(v) for k, v in sorted(by_dur.items())},
        "by_onset": {k: dict(v) for k, v in sorted(by_onset.items())},
        "missed_caught_by_individual": dict(missed_caught),
        "missed_max_prob_bins": dict(missed_prob_bins),
        "fa_agreement": dict(fa_agreement),
        "early_agreement": dict(early_agreement),
        "early_cases": early_cases[:12],
        "fa_cases": fa_cases[:12],
        "closest_missed": missed_cases[:12],
    }


def _find_cached_npy(stem: str, cache_dir: Path | None) -> Path | None:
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


def _compute_bg_stats_for_video(
    rec: Any,
    chunk_rows: Sequence[tuple[float, float, float]],
    npy_path: Path | None,
    target_fps: float = config.TARGET_FPS,
    clip_len: int = config.CLIP_LEN,
) -> list[list[float]]:
    if not chunk_rows:
        return []
    out: list[list[float]] = []
    if npy_path is not None:
        arr = np.load(npy_path, mmap_mode="r")
        ref = make_initial_bg_ref([arr[i] for i in range(min(3, len(arr)))])
        for t0, _t1, _p in chunk_rows:
            s_idx = max(0, int(round(float(t0) * target_fps)))
            e_idx = min(len(arr), s_idx + clip_len)
            if e_idx <= s_idx:
                out.append([0.0, 0.0])
                continue
            frames = [arr[i] for i in range(max(s_idx, e_idx - 3), e_idx)]
            md, p95 = compute_chunk_bg_change(frames, ref)
            out.append([md, p95])
        return out

    from src.dataset import sample_clip_at_fps

    init_frames = sample_clip_at_fps(
        rec.video_path, t_start=0.0, clip_len=min(3, clip_len), target_fps=target_fps,
        resize_wh=(160, 160), fallback_fps=rec.fps,
    )
    ref = make_initial_bg_ref([init_frames[i] for i in range(len(init_frames))])
    for t0, _t1, _p in chunk_rows:
        c_frames = sample_clip_at_fps(
            rec.video_path, t_start=float(t0), clip_len=clip_len, target_fps=target_fps,
            resize_wh=(160, 160), fallback_fps=rec.fps,
        )
        md, p95 = compute_chunk_bg_change([c_frames[i] for i in range(len(c_frames))], ref)
        out.append([md, p95])
    return out


def _load_or_compute_bg_stats(
    chunks_ref: Chunks,
    cache_fp: Path,
    cache_dir: Path | None,
) -> dict[str, list[list[float]]]:
    if cache_fp.is_file():
        data = json.loads(cache_fp.read_text(encoding="utf-8"))
        if set(chunks_ref).issubset(set(data)):
            print(f"[BG] Riuso cache {cache_fp} ({len(data)} video).")
            return data

    print(f"[BG] Calcolo diff causale rispetto a frame_0..2 su {len(chunks_ref)} video di train/...")
    records_by_stem = {r.stem: r for r in load_video_records(config.TRAIN_DIR)}
    out: dict[str, list[list[float]]] = {}
    for idx, stem in enumerate(sorted(chunks_ref), 1):
        rec = records_by_stem[stem]
        npy = _find_cached_npy(stem, cache_dir)
        out[stem] = _compute_bg_stats_for_video(rec, chunks_ref[stem], npy)
        if idx % 50 == 0 or idx == len(chunks_ref):
            print(f"    elaborati {idx}/{len(chunks_ref)} video...")
    cache_fp.parent.mkdir(parents=True, exist_ok=True)
    cache_fp.write_text(json.dumps(out), encoding="utf-8")
    return out


def _print_error_analysis(report: dict[str, Any]) -> None:
    print(f"\n=== 1. ERROR ANALYSIS E19 (50/50 VJ[Z0.25]+VM-v4 @ {report['threshold']:.2f}, n={report['n_videos']}) ===")
    ov = report["overall"]
    sc = ov.get("status_counts", {})
    print(
        f"Overall: F1={ov['f1']:.4f} | P={ov['precision']:.3f} R={ov['recall']:.3f} | "
        f"e={sc.get('mislocalized_early', 0)} fa={sc.get('false_alarm', 0)} m={sc.get('missed', 0)} late={sc.get('mislocalized_late', 0)}"
    )
    print("By event_type :", report["by_event"])
    print("By time_of_day:", report["by_tod"])
    print("By duration   :", report["by_duration"])
    print("By onset      :", report["by_onset"])
    print("Missed caught by solo model:", report["missed_caught_by_individual"], "| max_p bins:", report["missed_max_prob_bins"])
    print("FA agreement   :", report["fa_agreement"])
    print("Early agreement:", report["early_agreement"])
    print("\nTop FA cases:")
    for r in report["fa_cases"]:
        print(f"  {r['stem']} ({r['tod']}, pred={r['pred']}s) | p_vj={r['p_vj']:.3f} p_vm={r['p_vm']:.3f}")
    print("\nTop Early cases:")
    for r in report["early_cases"]:
        print(f"  {r['stem']} ({r['event_type']}, {r['tod']}, g={r['g']}s, pred={r['pred']}s) | p_vj={r['p_vj']:.3f} p_vm={r['p_vm']:.3f}")
    print("\nClosest Missed cases (highest max prob < thr):")
    for r in report["closest_missed"]:
        print(f"  {r['stem']} ({r['event_type']}, {r['tod']}, g={r['g']}s) | max e19={r['max_p_e19']:.3f} vj={r['max_p_vj']:.3f} vm={r['max_p_vm']:.3f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diagnostica OOF: Error Analysis E19 + Trio 3 famiglie + BG-change causale")
    p.add_argument("--vj-dir", type=Path, default=Path("results_cv/vjepa2_vitl_ssv2_v4"))
    p.add_argument("--vm-dir", type=Path, default=Path("results_cv/videomae_base_ssv2_v4_llrd"))
    p.add_argument("--r2-dir", type=Path, default=Path("results_cv/r2plus1d_v3_kd"))
    p.add_argument("--scene-stats", type=Path, default=Path("results_cv/chunk_scene_stats_train.json"))
    p.add_argument("--eval-bg-gate", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--zoom-weight", type=float, default=0.25)
    p.add_argument("--zoom-gate", type=float, default=8.0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=1000)
    return p.parse_args()


def main() -> None:
    from eval_tta_zoom import _detailed_summary, _row_day_night

    args = parse_args()
    gt = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    vj_raw, fold_of = load_tta_zoom_raw(args.vj_dir, folds=args.folds)
    stats = json.loads(args.scene_stats.read_text(encoding="utf-8")) if args.scene_stats.is_file() else None
    vj = _build_variant(vj_raw, stats, zoom_weight=args.zoom_weight, zoom_gate=args.zoom_gate)
    vm, _ = load_oof_json_chunks(args.vm_dir, folds=args.folds)
    r2, _ = load_oof_json_chunks(args.r2_dir, folds=args.folds)

    # 1. Error analysis E19
    err_report = analyze_e19_errors(vj, vm, gt, threshold=0.50)
    _print_error_analysis(err_report)

    # 2. Trio 3-family (raw & Nested OOF Temp Scaled)
    weight_grid = (
        (0.50, 0.50, 0.00),
        (0.45, 0.40, 0.15),
        (0.45, 0.35, 0.20),
        (0.40, 0.40, 0.20),
        (0.50, 0.35, 0.15),
        (0.50, 0.30, 0.20),
    )
    print("\n=== 2a. TRIO 3 FAMIGLIE RAW: VJ[Z0.25] + VM-v4 + R(2+1)D-KD (400 video OOF) ===")
    best_trio: tuple[tuple[float, float], str, Chunks, float] | None = None
    for wa, wb, wc in weight_grid:
        bl = blend_three(vj, vm, r2, wa, wb, wc)
        for thr in (0.45, 0.50):
            evals = evaluate_pooled(bl, gt, thr)
            lbl = f"raw {int(wa*100)}/{int(wb*100)}/{int(wc*100)} @{thr:.2f}"
            print(" ", _row_day_night(lbl, evals))
            m = _metrics(evals)
            d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
            cand = ((float(m["f1"]), -d_val), lbl, bl, thr)
            if wc > 0.0 and (best_trio is None or cand[0] > best_trio[0]):
                best_trio = cand

    tv, mj, sj = fit_temperature_oof(vj, gt, fold_of, args.folds)
    tm, mm, sm = fit_temperature_oof(vm, gt, fold_of, args.folds)
    tr, mr, sr = fit_temperature_oof(r2, gt, fold_of, args.folds)
    print(f"\n[Nested OOF Temp] T_VJ={mj:.3f}+-{sj:.3f} | T_VM={mm:.3f}+-{sm:.3f} | T_R2={mr:.3f}+-{sr:.3f}")
    vjc = apply_fold_temperatures(vj, fold_of, tv)
    vmc = apply_fold_temperatures(vm, fold_of, tm)
    r2c = apply_fold_temperatures(r2, fold_of, tr)

    print("\n=== 2b. TRIO 3 FAMIGLIE CALIBRATO OOF (Nested Temp Scaling) ===")
    for wa, wb, wc in weight_grid:
        bl = blend_three(vjc, vmc, r2c, wa, wb, wc)
        for thr in (0.45, 0.50):
            evals = evaluate_pooled(bl, gt, thr)
            lbl = f"cal {int(wa*100)}/{int(wb*100)}/{int(wc*100)} @{thr:.2f}"
            print(" ", _row_day_night(lbl, evals))
            m = _metrics(evals)
            d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
            cand = ((float(m["f1"]), -d_val), lbl, bl, thr)
            if wc > 0.0 and (best_trio is None or cand[0] > best_trio[0]):
                best_trio = cand

    e19_chunks = blend_three(vj, vm, r2, 0.50, 0.50, 0.00)
    _detailed_summary("Rif. E19 raw 50/50", e19_chunks, gt, fold_of, args.folds, 0.50, args.bootstrap)
    if best_trio is not None:
        _detailed_summary(f"Miglior Trio ({best_trio[1]})", best_trio[2], gt, fold_of, args.folds, best_trio[3], args.bootstrap)

    # 3. Causal frame_0 background-change diagnostic & soft gating
    if args.eval_bg_gate:
        bg_cache_fp = Path("results_cv/chunk_bg_stats_train.json")
        bg_stats = _load_or_compute_bg_stats(e19_chunks, bg_cache_fp, args.cache_dir)
        evals_e19 = {e.stem: e for e in evaluate_pooled(e19_chunks, gt, 0.50)}
        tp_p95: list[float] = []
        fa_early_p95: list[float] = []
        tn_p95: list[float] = []
        for s, rows in e19_chunks.items():
            ev_s = evals_e19[s]
            st_rows = bg_stats.get(s, [])
            idx = _first_trigger_idx(rows, 0.50)
            if ev_s.status.startswith("tp_") and idx is not None and idx < len(st_rows):
                tp_p95.append(float(st_rows[idx][1]))
            elif ev_s.status in ("false_alarm", "mislocalized_early") and idx is not None and idx < len(st_rows):
                fa_early_p95.append(float(st_rows[idx][1]))
            elif ev_s.status == "tn":
                tn_p95.extend(float(r[1]) for r in st_rows)

        print("\n=== 3. DIAGNOSTICA CAMBIAMENTO SFONDO CAUSALE (vs frame_0..2) ===")
        if tp_p95:
            print(f"  TP trigger p95_diff mediana  : {float(np.median(tp_p95)):.3f} (n={len(tp_p95)})")
        if fa_early_p95:
            print(f"  FA/early trigger p95 mediana : {float(np.median(fa_early_p95)):.3f} (n={len(fa_early_p95)})")
        if tn_p95:
            print(f"  TN tutti chunk p95 mediana   : {float(np.median(tn_p95)):.3f} (n={len(tn_p95)})")

        print("\n--- Soft-gating causale su E19 @0.50 (if p95_diff < bg_thr: p *= factor) ---")
        for bg_thr in (0.15, 0.25, 0.35, 0.45):
            for factor in (0.5, 0.7):
                gated: Chunks = {}
                for s, rows in e19_chunks.items():
                    st_rows = bg_stats.get(s, [])
                    gated[s] = [
                        (
                            t0,
                            t1,
                            float(p) * factor if (i < len(st_rows) and float(st_rows[i][1]) < bg_thr) else float(p),
                        )
                        for i, (t0, t1, p) in enumerate(rows)
                    ]
                print(" ", _row_day_night(f"bg<{bg_thr:.2f} x{factor:.1f} @0.50", evaluate_pooled(gated, gt, 0.50)))


if __name__ == "__main__":
    main()
