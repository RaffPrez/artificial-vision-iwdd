"""Valutazione OOF in pochi secondi per coppie a 2 modelli SOLO su dataset/train/ (400 video).

Legge direttamente i file `oof_fold0..4.json` gia' generati da `run_cv.py`,
senza ri-estrarre nulla e senza mai leggere `dataset/val/`.

Uso (Colab):
    python -u eval_oof_pair.py \
      --dir-a results_cv/videomae_base_ssv2_v3 \
      --dir-b results_cv/r2plus1d_v3_ema
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import config
import eval as ev
from eval_ensemble import _blend_chunks_multi, _generate_weight_grid, _selection_key
from run_cv import _metrics, _row, bootstrap_f1_ci, evaluate_pooled

Chunks = dict[str, list[tuple[float, float, float]]]


def load_oof_json_chunks(cv_dir: Path, folds: int = 5) -> tuple[Chunks, dict[str, int]]:
    """Carica e fonde `oof_fold0..k-1.json` di una run CV restituendo (chunks, fold_of)."""
    cv_dir = Path(cv_dir)
    pooled: Chunks = {}
    fold_of: dict[str, int] = {}
    missing: list[Path] = []
    for k in range(folds):
        fp = cv_dir / f"oof_fold{k}.json"
        if not fp.is_file():
            missing.append(fp)
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        for stem, ch in data.items():
            pooled[stem] = [(float(c[0]), float(c[1]), float(c[2])) for c in ch]
            fold_of[stem] = k
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"File OOF mancanti in {cv_dir}: {missing_str}. Completa tutti i {folds} fold prima di valutare la coppia."
        )
    return pooled, fold_of


def _summarize_candidate(
    label: str,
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

    per_fold = []
    for i in range(folds):
        sub = [e for e in evals if fold_of.get(e.stem) == i]
        if sub:
            per_fold.append(float(_metrics(sub)["f1"]))

    print(f"\n>>> {label} (thr={thr:.2f})")
    print(f"    F1 pooled : {m['f1']:.4f}  (IC 95% bootstrap: [{lo:.4f}, {hi:.4f}])")
    print(f"    Breakdown : stR={st_r:.3f} dyR={dy_r:.3f} | day={day_f1:.3f} night={night_f1:.3f}")
    if per_fold:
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
        "breakdown": {
            "static_recall": st_r,
            "dynamic_recall": dy_r,
            "day_f1": day_f1,
            "night_f1": night_f1,
        },
        "f1_per_fold": per_fold,
    }


def evaluate_pair_oof(
    dir_a: Path,
    dir_b: Path,
    weights_grid: Sequence[tuple[float, float]] = (
        (0.5, 0.5),
        (0.6, 0.4),
        (0.7, 0.3),
        (0.4, 0.6),
    ),
    thresholds: Sequence[float] = (0.40, 0.45, 0.50, 0.55, 0.60),
    folds: int = 5,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Confronta A, B e tutte le combinazioni (wa, wb) x soglie sui video OOF di train/."""
    chunks_a_all, fold_of_a = load_oof_json_chunks(dir_a, folds=folds)
    chunks_b_all, _ = load_oof_json_chunks(dir_b, folds=folds)
    common = sorted(set(chunks_a_all) & set(chunks_b_all))
    if not common:
        raise RuntimeError(f"Nessun video in comune tra {dir_a} e {dir_b}.")

    chunks_a = {s: chunks_a_all[s] for s in common}
    chunks_b = {s: chunks_b_all[s] for s in common}
    fold_of = {s: fold_of_a[s] for s in common}

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in common}

    name_a = dir_a.name
    name_b = dir_b.name
    print(f"=== VALUTAZIONE COPPIA OOF (train/={len(common)} video, val/ intoccato) ===")
    print(f"Modello A: {dir_a} | Modello B: {dir_b}\n")

    solo_a: dict[str, Any] = {}
    print(f"--- Solo {name_a} ---")
    for thr in thresholds:
        m = _metrics(evaluate_pooled(chunks_a, gt, float(thr)))
        print(_row(f"A thr={thr:.2f}", m))
        solo_a[f"{thr:.2f}"] = m

    solo_b: dict[str, Any] = {}
    print(f"\n--- Solo {name_b} ---")
    for thr in thresholds:
        m = _metrics(evaluate_pooled(chunks_b, gt, float(thr)))
        print(_row(f"B thr={thr:.2f}", m))
        solo_b[f"{thr:.2f}"] = m

    print(f"\n--- Coppia {name_a} + {name_b} ---")
    candidates: list[tuple[tuple[float, float, float, float], tuple[float, float], float, Chunks, dict[str, Any]]] = []
    pair_rows: list[dict[str, Any]] = []
    for wa, wb in weights_grid:
        blended = _blend_chunks_multi([chunks_a, chunks_b], [wa, wb])
        for thr in thresholds:
            thr_f = float(thr)
            m = _metrics(evaluate_pooled(blended, gt, thr_f))
            tag = f"{int(round(wa * 100))}/{int(round(wb * 100))} @{thr_f:.2f}"
            print(_row(tag, m))
            candidates.append((_selection_key([wa, wb], thr_f, m), (wa, wb), thr_f, blended, m))
            pair_rows.append(
                {
                    "weights": [wa, wb],
                    "threshold": thr_f,
                    "f1": float(m["f1"]),
                    "precision": float(m["precision"]),
                    "recall": float(m["recall"]),
                    "delay_abs_mean": m["delay_abs_mean"],
                    "status_counts": m.get("status_counts", {}),
                }
            )

    best_global = max(candidates, key=lambda item: item[0])
    _, best_w, best_thr, best_chunks, _ = best_global
    summary_best = _summarize_candidate(
        f"Migliore globale ({best_w[0]:.1f}*{name_a} + {best_w[1]:.1f}*{name_b})",
        best_chunks,
        gt,
        fold_of,
        folds,
        best_thr,
        n_boot,
    )

    cands_050 = [c for c in candidates if abs(c[2] - 0.50) < 1e-6]
    summary_050 = None
    if cands_050:
        _, best_w_050, _, best_chunks_050, _ = max(cands_050, key=lambda item: item[0])
        if best_w_050 != best_w or abs(best_thr - 0.50) >= 1e-6:
            summary_050 = _summarize_candidate(
                f"Migliore @0.50 ({best_w_050[0]:.1f}*{name_a} + {best_w_050[1]:.1f}*{name_b})",
                best_chunks_050,
                gt,
                fold_of,
                folds,
                0.50,
                n_boot,
            )

    return {
        "n_videos": len(common),
        "dir_a": str(dir_a),
        "dir_b": str(dir_b),
        "solo_a": solo_a,
        "solo_b": solo_b,
        "pair_grid": pair_rows,
        "best_global": {"weights": list(best_w), **summary_best},
        "best_at_050": (
            {"weights": list(best_w_050), **summary_050} if summary_050 is not None else None
        ),
    }


def evaluate_trio_oof(
    dir_a: Path,
    dir_b: Path,
    dir_c: Path,
    thresholds: Sequence[float] = (0.40, 0.45, 0.50, 0.55),
    folds: int = 5,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Valuta una tripletta di modelli sui file OOF di train/ (val/ intoccato)."""
    chunks_a_all, fold_of_a = load_oof_json_chunks(dir_a, folds=folds)
    chunks_b_all, _ = load_oof_json_chunks(dir_b, folds=folds)
    chunks_c_all, _ = load_oof_json_chunks(dir_c, folds=folds)
    common = sorted(set(chunks_a_all) & set(chunks_b_all) & set(chunks_c_all))
    if not common:
        raise RuntimeError(f"Nessun video in comune tra {dir_a}, {dir_b} e {dir_c}.")

    chunks_a = {s: chunks_a_all[s] for s in common}
    chunks_b = {s: chunks_b_all[s] for s in common}
    chunks_c = {s: chunks_c_all[s] for s in common}
    fold_of = {s: fold_of_a[s] for s in common}

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in common}

    print(f"=== VALUTAZIONE TRIO OOF (train/={len(common)} video, val/ intoccato) ===")
    print(f"A: {dir_a.name} | B: {dir_b.name} | C: {dir_c.name}\n")

    solo: dict[str, Any] = {}
    for lbl, ch in ((dir_a.name, chunks_a), (dir_b.name, chunks_b), (dir_c.name, chunks_c)):
        print(f"--- Solo {lbl} ---")
        solo[lbl] = {}
        for thr in (0.45, 0.50):
            m = _metrics(evaluate_pooled(ch, gt, thr))
            print(_row(f"thr={thr:.2f}", m))
            solo[lbl][f"{thr:.2f}"] = m

    candidates: list[tuple[tuple[float, float, float, float], tuple[float, ...], float, Chunks, dict[str, Any]]] = []
    for w in _generate_weight_grid(3):
        blended = _blend_chunks_multi([chunks_a, chunks_b, chunks_c], w)
        for thr in thresholds:
            thr_f = float(thr)
            m = _metrics(evaluate_pooled(blended, gt, thr_f))
            candidates.append((_selection_key(w, thr_f, m), w, thr_f, blended, m))

    top10 = sorted(candidates, key=lambda item: item[0], reverse=True)[:10]
    print("\n--- Top 10 Combinazioni Trio ---")
    for _, w, thr_f, _, m in top10:
        tag = f"{int(round(w[0]*100))}/{int(round(w[1]*100))}/{int(round(w[2]*100))} @{thr_f:.2f}"
        print(_row(tag, m))

    _, best_w, best_thr, best_chunks, _ = top10[0]
    summary_best = _summarize_candidate(
        f"Miglior Trio ({best_w[0]:.2f}/{best_w[1]:.2f}/{best_w[2]:.2f})",
        best_chunks, gt, fold_of, folds, best_thr, n_boot,
    )

    cands_050 = [c for c in candidates if abs(c[2] - 0.50) < 1e-6]
    summary_050 = None
    best_w_050 = best_w
    if cands_050:
        _, best_w_050, _, best_chunks_050, _ = max(cands_050, key=lambda item: item[0])
        if best_w_050 != best_w or abs(best_thr - 0.50) >= 1e-6:
            summary_050 = _summarize_candidate(
                f"Miglior Trio @0.50 ({best_w_050[0]:.2f}/{best_w_050[1]:.2f}/{best_w_050[2]:.2f})",
                best_chunks_050, gt, fold_of, folds, 0.50, n_boot,
            )

    return {
        "n_videos": len(common),
        "dir_a": str(dir_a),
        "dir_b": str(dir_b),
        "dir_c": str(dir_c),
        "solo": solo,
        "top10": [
            {
                "weights": list(w),
                "threshold": thr_f,
                "f1": float(m["f1"]),
                "precision": float(m["precision"]),
                "recall": float(m["recall"]),
                "delay_abs_mean": m["delay_abs_mean"],
                "status_counts": m.get("status_counts", {}),
            }
            for _, w, thr_f, _, m in top10
        ],
        "best_global": {"weights": list(best_w), **summary_best},
        "best_at_050": (
            {"weights": list(best_w_050), **summary_050} if summary_050 is not None else None
        ),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Valuta coppia o trio di modelli sui file OOF di train/ (val/ intoccato)")
    p.add_argument("--dir-a", type=Path, required=True, help="Cartella CV del Modello A")
    p.add_argument("--dir-b", type=Path, required=True, help="Cartella CV del Modello B")
    p.add_argument("--dir-c", type=Path, default=None, help="Cartella CV opzionale del Modello C (Trio OOF)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.40, 0.45, 0.50, 0.55, 0.60]
    )
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--save-json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dir_c is not None:
        report = evaluate_trio_oof(
            dir_a=args.dir_a,
            dir_b=args.dir_b,
            dir_c=args.dir_c,
            thresholds=args.thresholds,
            folds=args.folds,
            n_boot=args.bootstrap,
        )
    else:
        report = evaluate_pair_oof(
            dir_a=args.dir_a,
            dir_b=args.dir_b,
            thresholds=args.thresholds,
            folds=args.folds,
            n_boot=args.bootstrap,
        )
    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nReport salvato in: {args.save_json}")


if __name__ == "__main__":
    main()
