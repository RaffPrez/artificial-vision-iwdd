"""Valutazione OOF paritaria per ensemble a 2 o 3 modelli SOLO su dataset/train/ (400 video).

Legge direttamente i file `oof_fold0..4.json` generati da `run_cv.py`,
senza ri-estrarre nulla e senza mai toccare `dataset/val/`.

Uso (Colab / locale):
    python -u eval_oof_ensemble.py \
      --dirs results_cv/videomae_base_ssv2_v3 results_cv/swin3d_b_v3 results_cv/r2plus1d_v3_kd \
      --save-json results_cv/trio_videomae_swin_r2p1d_kd.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import config
import eval as ev
from eval_ensemble import _blend_chunks_multi, _fmt_weights, _generate_weight_grid, _selection_key
from eval_oof_pair import Chunks, _summarize_candidate, load_oof_json_chunks
from run_cv import _metrics, _row, evaluate_pooled


def evaluate_ensemble_oof(
    cv_dirs: Sequence[Path],
    thresholds: Sequence[float] = (0.40, 0.45, 0.50, 0.55, 0.60),
    folds: int = 5,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Confronta singoli, media semplice 1/N e griglia pesi prudente sui 400 video OOF."""
    dirs = [Path(d) for d in cv_dirs]
    n_models = len(dirs)
    if n_models < 2:
        raise ValueError(f"Specifica almeno 2 cartelle CV in --dirs (ricevute {n_models}).")

    loaded = [load_oof_json_chunks(d, folds=folds) for d in dirs]
    common = sorted(set.intersection(*(set(ch.keys()) for ch, _ in loaded)))
    if not common:
        raise RuntimeError("Nessun video in comune tra le cartelle CV specificate.")

    chunk_maps: list[Chunks] = [{s: ch[s] for s in common} for ch, _ in loaded]
    fold_of = {s: loaded[0][1][s] for s in common}
    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in common}
    names = [d.name for d in dirs]

    print(f"=== VALUTAZIONE ENSEMBLE OOF ({n_models} modelli | train/={len(common)} video | val/ intoccato) ===")
    for i, d in enumerate(dirs, 1):
        print(f"  M{i}: {d}")

    singles_report: dict[str, dict[str, Any]] = {}
    print("\n--- Singoli modelli (best su soglie) ---")
    for name, cmap in zip(names, chunk_maps):
        best_thr, best_m = max(
            ((float(t), _metrics(evaluate_pooled(cmap, gt, float(t)))) for t in thresholds),
            key=lambda x: _selection_key([1.0], x[0], x[1]),
        )
        m_050 = _metrics(evaluate_pooled(cmap, gt, 0.50))
        print(_row(f"{name[:20]} @0.50", m_050))
        if abs(best_thr - 0.50) > 1e-6:
            print(_row(f"{name[:20]} @{best_thr:.2f}", best_m))
        singles_report[name] = {"at_050": m_050, "best_thr": best_thr, "best": best_m}

    equal_w = tuple(1.0 / n_models for _ in range(n_models))
    if n_models == 2:
        weight_grid: list[tuple[float, ...]] = [(0.5, 0.5), (0.6, 0.4), (0.7, 0.3), (0.4, 0.6), (0.3, 0.7)]
    else:
        weight_grid = _generate_weight_grid(n_models)

    candidates: list[tuple[tuple[float, float, float, float], tuple[float, ...], float, Chunks, dict[str, Any]]] = []
    eq_candidates: list[tuple[tuple[float, float, float, float], tuple[float, ...], float, Chunks, dict[str, Any]]] = []

    print(f"\n--- Media semplice {_fmt_weights(equal_w)} (zero taratura pesi) ---")
    eq_blended = _blend_chunks_multi(chunk_maps, equal_w)
    for thr in thresholds:
        thr_f = float(thr)
        m = _metrics(evaluate_pooled(eq_blended, gt, thr_f))
        print(_row(f"EQ {_fmt_weights(equal_w)} @{thr_f:.2f}", m))
        item = (_selection_key(equal_w, thr_f, m), equal_w, thr_f, eq_blended, m)
        eq_candidates.append(item)

    for w_tuple in weight_grid:
        blended = eq_blended if w_tuple == equal_w else _blend_chunks_multi(chunk_maps, w_tuple)
        for thr in thresholds:
            thr_f = float(thr)
            m = _metrics(evaluate_pooled(blended, gt, thr_f))
            candidates.append((_selection_key(w_tuple, thr_f, m), w_tuple, thr_f, blended, m))

    candidates_sorted = sorted(candidates, key=lambda x: x[0], reverse=True)
    print(f"\n--- Top 10 combinazioni su {len(candidates_sorted)} testate (OOF {len(common)} video) ---")
    for _, w_t, thr_f, _, m in candidates_sorted[:10]:
        print(_row(f"{_fmt_weights(w_t)} @{thr_f:.2f}", m))

    _, best_eq_w, best_eq_thr, best_eq_chunks, _ = max(eq_candidates, key=lambda x: x[0])
    sum_eq_best = _summarize_candidate(
        f"Media semplice {_fmt_weights(best_eq_w)} (miglior soglia)",
        best_eq_chunks, gt, fold_of, folds, best_eq_thr, n_boot,
    )
    sum_eq_050 = _summarize_candidate(
        f"Media semplice {_fmt_weights(equal_w)} (@0.50 fissa)",
        eq_blended, gt, fold_of, folds, 0.50, n_boot,
    )

    _, best_w, best_thr, best_chunks, _ = candidates_sorted[0]
    sum_global = _summarize_candidate(
        f"Migliore globale ({_fmt_weights(best_w)} su {' + '.join(names)})",
        best_chunks, gt, fold_of, folds, best_thr, n_boot,
    )

    cands_050 = [c for c in candidates_sorted if abs(c[2] - 0.50) < 1e-6]
    sum_050 = None
    best_w_050 = None
    if cands_050:
        _, best_w_050, _, best_chunks_050, _ = cands_050[0]
        sum_050 = _summarize_candidate(
            f"Migliore @0.50 ({_fmt_weights(best_w_050)})",
            best_chunks_050, gt, fold_of, folds, 0.50, n_boot,
        )

    return {
        "n_videos": len(common),
        "dirs": [str(d) for d in dirs],
        "names": names,
        "singles": singles_report,
        "equal_weights_at_050": {"weights": list(equal_w), **sum_eq_050},
        "equal_weights_best": {"weights": list(best_eq_w), **sum_eq_best},
        "best_global": {"weights": list(best_w), **sum_global},
        "best_at_050": (
            {"weights": list(best_w_050), **sum_050} if (sum_050 is not None and best_w_050 is not None) else None
        ),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Valuta ensemble a 2 o 3 modelli sui file OOF di train/ (val/ intoccato)")
    p.add_argument("--dirs", type=Path, nargs="+", required=True, help="2 o 3 cartelle CV (es. results_cv/...)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.40, 0.45, 0.50, 0.55, 0.60])
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--save-json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate_ensemble_oof(
        cv_dirs=args.dirs,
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
