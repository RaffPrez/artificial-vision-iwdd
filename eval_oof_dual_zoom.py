"""Passo 1 (0 ri-training, ~5s, val/ intoccato):
Valuta in 5-fold CV OOF su tutti i 400 video di `dataset/train/`:
  1. Motion-Zoom 2x su ENTRAMBI i modelli (V-JEPA 2 + VideoMAE-v4)
  2. Logit Blending vs Probability Blending (0 parametri extra)
  3. Nested OOF Temperature Scaling (T stimata su 4 fold e applicata al 5o fold)

Uso (Colab):
    python -u eval_oof_dual_zoom.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import config
import eval as ev
from eval_tta_zoom import _detailed_summary, _row_day_night
from run_cv import _metrics, evaluate_pooled
from src.tta_zoom import combine_tta_zoom_prob

RawChunks = dict[str, list[list[float]]]
Chunks = dict[str, list[tuple[float, float, float]]]


def _prob_to_logit(p: float, eps: float = 1e-6) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return float(math.log(pc / (1.0 - pc)))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return float(1.0 / (1.0 + ez))
    ez = math.exp(z)
    return float(ez / (1.0 + ez))


def blend_chunks_pair(
    chunks_a: Chunks,
    chunks_b: Chunks,
    wa: float,
    wb: float,
    mode: str = "prob",
    temp_a: float = 1.0,
    temp_b: float = 1.0,
) -> Chunks:
    """Combina le probabilita' chunk-per-chunk di 2 modelli (prob o logit blend)."""
    if mode not in ("prob", "logit"):
        raise ValueError(f"mode deve essere 'prob' o 'logit', ricevuto '{mode}'.")
    tot = float(wa) + float(wb)
    if tot <= 0.0:
        raise ValueError("La somma dei pesi wa + wb deve essere > 0.")
    na = float(wa) / tot
    nb = float(wb) / tot
    ta = max(1e-3, float(temp_a))
    tb = max(1e-3, float(temp_b))

    common = sorted(set(chunks_a) & set(chunks_b))
    out: Chunks = {}
    for stem in common:
        ra = chunks_a[stem]
        rb = chunks_b[stem]
        n = min(len(ra), len(rb))
        rows: list[tuple[float, float, float]] = []
        for i in range(n):
            t0, t1, pa = ra[i]
            pb = rb[i][2]
            za = _prob_to_logit(pa) / ta
            zb = _prob_to_logit(pb) / tb
            if mode == "logit":
                p = _sigmoid(na * za + nb * zb)
            else:
                p = na * _sigmoid(za) + nb * _sigmoid(zb)
            rows.append((float(t0), float(t1), float(p)))
        out[stem] = rows
    return out


def _collect_chunk_logits_targets(
    chunks: Chunks,
    gt: dict[str, Any],
) -> dict[str, tuple[list[float], list[float]]]:
    """Costruisce coppie (logit, target) pulite per ogni video (ignora coda post-azione)."""
    per_video: dict[str, tuple[list[float], list[float]]] = {}
    for stem, rows in chunks.items():
        if stem not in gt:
            continue
        info = gt[stem]
        is_pos = str(info.get("label", "false")).lower() == "true"
        g = float(info.get("timestamp", -1.0)) if is_pos else -1.0
        logits: list[float] = []
        targets: list[float] = []
        for t0, t1, p in rows:
            if not is_pos:
                logits.append(_prob_to_logit(p))
                targets.append(0.0)
            else:
                if max(float(t0), g - 0.6) < min(float(t1), g + 3.6):
                    logits.append(_prob_to_logit(p))
                    targets.append(1.0)
                elif float(t1) <= g - 0.5:
                    logits.append(_prob_to_logit(p))
                    targets.append(0.0)
        if logits:
            per_video[stem] = (logits, targets)
    return per_video


def fit_temperature_oof(
    chunks: Chunks,
    gt: dict[str, Any],
    fold_of: dict[str, int],
    folds: int = 5,
) -> tuple[dict[int, float], float, float]:
    """Stima Nested OOF Temperature Scaling minimizzando BCE sui soli `folds - 1` fold di train."""
    per_video = _collect_chunk_logits_targets(chunks, gt)
    coarse_grid = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0]
    temp_per_fold: dict[int, float] = {}

    for k in range(folds):
        tr_logits: list[float] = []
        tr_targets: list[float] = []
        for stem, (ls, ts) in per_video.items():
            if fold_of.get(stem, -1) != k:
                tr_logits.extend(ls)
                tr_targets.extend(ts)
        if not tr_logits:
            temp_per_fold[k] = 1.0
            continue

        lt = torch.tensor(tr_logits, dtype=torch.float32)
        yt = torch.tensor(tr_targets, dtype=torch.float32)

        def _bce(temp: float) -> float:
            return float(F.binary_cross_entropy_with_logits(lt / float(temp), yt).item())

        best_t = min(coarse_grid, key=_bce)
        best_loss = _bce(best_t)
        lo = max(0.3, best_t - 0.2)
        hi = best_t + 0.2
        steps = int(round((hi - lo) / 0.02)) + 1
        for i in range(steps):
            cand = round(lo + 0.02 * i, 4)
            loss = _bce(cand)
            if loss < best_loss:
                best_loss = loss
                best_t = cand
        temp_per_fold[k] = float(best_t)

    vals = [temp_per_fold[k] for k in range(folds)]
    return temp_per_fold, float(np.mean(vals)), float(np.std(vals))


def apply_fold_temperatures(
    chunks: Chunks,
    fold_of: dict[str, int],
    temp_per_fold: dict[int, float],
) -> Chunks:
    """Applica a ogni video la temperatura `T` stimata rigorosamente out-of-fold."""
    out: Chunks = {}
    for stem, rows in chunks.items():
        temp = max(1e-3, float(temp_per_fold.get(fold_of.get(stem, -1), 1.0)))
        out[stem] = [
            (float(t0), float(t1), _sigmoid(_prob_to_logit(p) / temp))
            for t0, t1, p in rows
        ]
    return out


def load_tta_zoom_raw(cv_dir: Path, folds: int = 5) -> tuple[RawChunks, dict[str, int]]:
    """Carica e fonde `tta_zoom_fold0..k-1.json`."""
    cv_dir = Path(cv_dir)
    pooled: RawChunks = {}
    fold_of: dict[str, int] = {}
    missing: list[Path] = []
    for k in range(folds):
        fp = cv_dir / f"tta_zoom_fold{k}.json"
        if not fp.is_file():
            missing.append(fp)
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        for stem, rows in data.items():
            pooled[stem] = rows
            fold_of[stem] = k
    if missing:
        raise FileNotFoundError(
            f"File tta_zoom mancanti in {cv_dir}: {', '.join(str(p) for p in missing)}"
        )
    return pooled, fold_of


def _build_variant(
    raw: RawChunks,
    scene_stats: dict[str, list[list[float]]] | None,
    zoom_weight: float,
    zoom_gate: float,
    luma_gate: float = 0.0,
    chroma_gate: float = 0.0,
    night_skip_tta: bool = False,
    pure_full: bool = False,
) -> Chunks:
    out: Chunks = {}
    for stem, rows in raw.items():
        st_rows = scene_stats.get(stem) if scene_stats is not None else None
        ch: list[tuple[float, float, float]] = []
        for i, c in enumerate(rows):
            if pure_full:
                p = float(c[2])
            else:
                luma = chroma = None
                if st_rows is not None and i < len(st_rows):
                    luma, chroma = float(st_rows[i][0]), float(st_rows[i][1])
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check OOF: Both-Zoom + Logit Blend + Nested Temp Scaling")
    p.add_argument("--dir-a", type=Path, default=Path("results_cv/vjepa2_vitl_ssv2_v4"))
    p.add_argument("--dir-b", type=Path, default=Path("results_cv/videomae_base_ssv2_v4_llrd"))
    p.add_argument("--scene-stats", type=Path, default=Path("results_cv/chunk_scene_stats_train.json"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--zoom-gate", type=float, default=8.0)
    p.add_argument("--bootstrap", type=int, default=1000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw_a, fold_of_a = load_tta_zoom_raw(args.dir_a, folds=args.folds)
    raw_b, _ = load_tta_zoom_raw(args.dir_b, folds=args.folds)
    common = sorted(set(raw_a) & set(raw_b))
    raw_a = {s: raw_a[s] for s in common}
    raw_b = {s: raw_b[s] for s in common}
    fold_of = {s: fold_of_a[s] for s in common}

    scene_stats: dict[str, list[list[float]]] | None = None
    if args.scene_stats.is_file():
        loaded = json.loads(args.scene_stats.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            scene_stats = loaded
            print(f"[SceneStats] Caricate stats scena da {args.scene_stats} ({len(scene_stats)} video).")
    else:
        print(f"[SceneStats] File {args.scene_stats} assente: i gate L/C useranno no-gate.")

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))  # SOLO train/, mai val/
    gt = {s: gt_all[s] for s in common}

    va: dict[str, Chunks] = {
        "VJ[Full]": _build_variant(raw_a, scene_stats, 0.0, args.zoom_gate, pure_full=True),
        "VJ[Z0.25]": _build_variant(raw_a, scene_stats, 0.25, args.zoom_gate),
        "VJ[Z0.25,C<3]": _build_variant(raw_a, scene_stats, 0.25, args.zoom_gate, chroma_gate=3.0),
        "VJ[Z0.35,C<3]": _build_variant(raw_a, scene_stats, 0.35, args.zoom_gate, chroma_gate=3.0),
    }
    vb: dict[str, Chunks] = {
        "VM[Full]": _build_variant(raw_b, scene_stats, 0.0, args.zoom_gate, pure_full=True),
        "VM[Z0.25]": _build_variant(raw_b, scene_stats, 0.25, args.zoom_gate),
        "VM[Z0.25,C<3]": _build_variant(raw_b, scene_stats, 0.25, args.zoom_gate, chroma_gate=3.0),
        "VM[L<65,C<3+noTTA]": _build_variant(
            raw_b, scene_stats, 0.25, args.zoom_gate, luma_gate=65.0, chroma_gate=3.0, night_skip_tta=True
        ),
        "VM[L<75,C<3.5+noTTA]": _build_variant(
            raw_b, scene_stats, 0.25, args.zoom_gate, luma_gate=75.0, chroma_gate=3.5, night_skip_tta=True
        ),
    }

    pair_defs: list[tuple[str, str, str]] = [
        ("E19 base (VJ[Z0.25]+VM[Full])", "VJ[Z0.25]", "VM[Full]"),
        ("VJ[Z0.25]+VM[Z0.25]", "VJ[Z0.25]", "VM[Z0.25]"),
        ("VJ[Z0.25,C<3]+VM[Z0.25,C<3]", "VJ[Z0.25,C<3]", "VM[Z0.25,C<3]"),
        ("VJ[Z0.25,C<3]+VM[L65,C3,nT]", "VJ[Z0.25,C<3]", "VM[L<65,C<3+noTTA]"),
        ("VJ[Z0.25,C<3]+VM[L75,C35,nT]", "VJ[Z0.25,C<3]", "VM[L<75,C<3.5+noTTA]"),
        ("VJ[Z0.35,C<3]+VM[L65,C3,nT]", "VJ[Z0.35,C<3]", "VM[L<65,C<3+noTTA]"),
    ]

    best_cand: tuple[tuple[float, float], str, Chunks, float] | None = None
    all_rows: list[dict[str, Any]] = []

    def _eval_and_log(section: str, label: str, ch: Chunks, thr: float) -> None:
        nonlocal best_cand
        evals = evaluate_pooled(ch, gt, thr)
        print(_row_day_night(f"{label} @{thr:.2f}", evals))
        m = _metrics(evals)
        by_tod = ev.group_breakdown(evals, "time_of_day", t_max=10.0, m_target=2.0)
        d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
        cand = ((float(m["f1"]), -d_val), f"{section}: {label}", ch, thr)
        if best_cand is None or cand[0] > best_cand[0]:
            best_cand = cand
        all_rows.append(
            {
                "section": section,
                "label": label,
                "threshold": thr,
                "f1": float(m["f1"]),
                "day_f1": float(by_tod.get("day", {}).get("f1", 0.0)),
                "night_f1": float(by_tod.get("night", {}).get("f1", 0.0)),
                "metrics": m,
            }
        )

    print(f"\n=== 1. BOTH-ZOOM — PROBABILITY BLEND ({len(common)} video OOF, val/ intoccato) ===")
    for lbl, ka, kb in pair_defs:
        for wa, wb in ((0.5, 0.5), (0.6, 0.4)):
            ch = blend_chunks_pair(va[ka], vb[kb], wa, wb, mode="prob")
            w_tag = f"{int(wa*10)}/{int(wb*10)}"
            for thr in (0.50, 0.45):
                _eval_and_log("both_zoom_prob", f"{w_tag} {lbl}", ch, thr)

    print(f"\n=== 2. BOTH-ZOOM — LOGIT BLEND (0 parametri extra) ===")
    for lbl, ka, kb in pair_defs:
        for wa, wb in ((0.5, 0.5), (0.6, 0.4)):
            ch = blend_chunks_pair(va[ka], vb[kb], wa, wb, mode="logit")
            w_tag = f"{int(wa*10)}/{int(wb*10)}"
            for thr in (0.50, 0.45):
                _eval_and_log("both_zoom_logit", f"{w_tag} {lbl}", ch, thr)

    print(f"\n=== 3. NESTED OOF TEMPERATURE SCALING ===")
    temp_info: dict[str, Any] = {}
    cal_a: dict[str, Chunks] = {}
    cal_b: dict[str, Chunks] = {}
    for ka in ("VJ[Z0.25]", "VJ[Z0.25,C<3]", "VJ[Z0.35,C<3]"):
        t_map, t_mean, t_std = fit_temperature_oof(va[ka], gt, fold_of, folds=args.folds)
        cal_a[ka] = apply_fold_temperatures(va[ka], fold_of, t_map)
        temp_info[ka] = {"per_fold": t_map, "mean": t_mean, "std": t_std}
        print(f"  Temp {ka:<22}: T = {t_mean:.3f} +- {t_std:.3f}  ({[round(t_map[i], 2) for i in range(args.folds)]})")
        for thr in (0.50, 0.45):
            _eval_and_log("temp_single", f"CAL {ka}", cal_a[ka], thr)
    for kb in ("VM[Full]", "VM[Z0.25,C<3]", "VM[L<65,C<3+noTTA]", "VM[L<75,C<3.5+noTTA]"):
        t_map, t_mean, t_std = fit_temperature_oof(vb[kb], gt, fold_of, folds=args.folds)
        cal_b[kb] = apply_fold_temperatures(vb[kb], fold_of, t_map)
        temp_info[kb] = {"per_fold": t_map, "mean": t_mean, "std": t_std}
        print(f"  Temp {kb:<22}: T = {t_mean:.3f} +- {t_std:.3f}  ({[round(t_map[i], 2) for i in range(args.folds)]})")

    print("\n--- Coppie calibrate (Nested OOF Temperature Scaling) ---")
    cal_pairs = [
        ("CAL VJ[Z0.25]+VM[Full]", "VJ[Z0.25]", "VM[Full]"),
        ("CAL VJ[Z0.25,C<3]+VM[Z0.25,C<3]", "VJ[Z0.25,C<3]", "VM[Z0.25,C<3]"),
        ("CAL VJ[Z0.25,C<3]+VM[L65,C3,nT]", "VJ[Z0.25,C<3]", "VM[L<65,C<3+noTTA]"),
        ("CAL VJ[Z0.35,C<3]+VM[L65,C3,nT]", "VJ[Z0.35,C<3]", "VM[L<65,C<3+noTTA]"),
    ]
    for mode in ("prob", "logit"):
        for lbl, ka, kb in cal_pairs:
            for wa, wb in ((0.5, 0.5), (0.6, 0.4)):
                ch = blend_chunks_pair(cal_a[ka], cal_b[kb], wa, wb, mode=mode)
                w_tag = f"{int(wa*10)}/{int(wb*10)}"
                for thr in (0.50, 0.45):
                    _eval_and_log(f"temp_{mode}", f"{mode} {w_tag} {lbl}", ch, thr)

    assert best_cand is not None
    best_summary = _detailed_summary(
        f"MIGLIOR CANDIDATO ({best_cand[1]})",
        best_cand[2],
        gt,
        fold_of,
        args.folds,
        best_cand[3],
        args.bootstrap,
    )

    out_fp = args.dir_a.parent / "dual_zoom_oof_report.json"
    out_fp.write_text(
        json.dumps(
            {
                "n_videos": len(common),
                "dir_a": str(args.dir_a),
                "dir_b": str(args.dir_b),
                "temperatures": temp_info,
                "best": {"label": best_cand[1], **best_summary},
                "rows": all_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nReport salvato in: {out_fp}")


if __name__ == "__main__":
    main()
