"""Valutazione pulita (Holdout-first) di singoli modelli ed Ensemble su MIVIA-IWDD-500.

Estrae gli score chunk-per-chunk una sola volta per modello sia sull'holdout interno
di dataset/train/ (80 video) sia su dataset/val/ (100 video), sceglie i pesi/soglia
SOLO sull'holdout (zero overfitting su val/) e stampa il confronto completo con VRAM.

Uso:
    python eval_ensemble.py \
      --weights weights/s3d_v2.pt weights/r2plus1d_v2.pt \
      --videos /content/val_local/videos \
      --labels /content/val_local/labels
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Sequence

import torch

import config
import eval as ev
from src.dataset import load_video_records, split_records_stratified
from src.model import load_checkpoint
from src.postprocess import OnlineDumpingPostprocessor
from test import analyze_video_streaming


def _extract_model_chunks(
    video_paths: list[Path],
    model: torch.nn.Module,
    meta: dict[str, Any],
    device: torch.device,
    stride_sec: float | None = None,
) -> dict[str, list[tuple[float, float, float]]]:
    """Restituisce {stem: [(t_start, t_end, raw_prob), ...]} per tutti i video."""
    out: dict[str, list[tuple[float, float, float]]] = {}
    pp = OnlineDumpingPostprocessor(threshold=1.1, persistence_k=1, smooth_prev=False)
    for idx, vp in enumerate(video_paths, 1):
        _, decisions = analyze_video_streaming(
            video_path=vp,
            model=model,
            meta=meta,
            device=device,
            postprocessor=pp,
            detector=None,
            stride_sec=stride_sec,
            verbose=False,
        )
        out[vp.stem] = [(d.t_start, d.t_end, d.raw_prob) for d in decisions]
        if idx % 25 == 0 or idx == len(video_paths):
            print(f"    elaborati {idx}/{len(video_paths)} video...")
    return out


def _blend_chunks_multi(
    chunk_maps: Sequence[dict[str, list[tuple[float, float, float]]]],
    weights: Sequence[float],
) -> dict[str, list[tuple[float, float, float]]]:
    """Combina gli score chunk-per-chunk di N modelli (media pesata causale)."""
    tot = sum(float(w) for w in weights) or 1.0
    norm_w = [float(w) / tot for w in weights]
    blended: dict[str, list[tuple[float, float, float]]] = {}
    first_map = chunk_maps[0]
    for stem in first_map:
        lists = [cm[stem] for cm in chunk_maps]
        n = min(len(lst) for lst in lists)
        blended[stem] = [
            (
                lists[0][i][0],
                lists[0][i][1],
                sum(w * lst[i][2] for w, lst in zip(norm_w, lists)),
            )
            for i in range(n)
        ]
    return blended


def _generate_weight_grid(n_models: int) -> list[tuple[float, ...]]:
    """Genera una griglia prudente (anti-overfit) di pesi per 2 o 3 modelli."""
    if n_models == 2:
        return [(0.5, 0.5), (0.6, 0.4), (0.4, 0.6)]
    if n_models == 3:
        grid: list[tuple[float, ...]] = [(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)]
        for a in range(1, 7):
            for b in range(1, 7):
                c = 10 - a - b
                if 1 <= c <= 6:
                    grid.append((a / 10.0, b / 10.0, c / 10.0))
        return grid
    raise ValueError(f"eval_ensemble.py supporta 2 o 3 modelli, ricevuti {n_models}.")


def _fmt_weights(weights: Sequence[float]) -> str:
    return "/".join(f"{int(round(w * 100))}" for w in weights)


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
    early = sc.get("mislocalized_early", 0)
    fa = sc.get("false_alarm", 0)
    missed = sc.get("missed", 0)
    vram = f"{m['gpu_gib']:.3f}G" if m.get("gpu_gib") is not None else "CPU"
    return (
        f"{name:<32} | F1={m['f1']:.4f} | P={m['precision']:.3f} R={m['recall']:.3f} | "
        f"D={d_str:<7} | stR={st_r:.3f} dyR={dy_r:.3f} | "
        f"day={day_f1:.3f} night={night_f1:.3f} | e={early} fa={fa} m={missed} | {vram}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valutazione Holdout-first di singoli modelli ed Ensemble")
    parser.add_argument(
        "--weights",
        type=Path,
        nargs="+",
        required=True,
        help="Due o tre checkpoint action (.pt), es: weights/s3d_v2.pt weights/r2plus1d_v2.pt weights/mvit_v2.pt",
    )
    parser.add_argument("--videos", type=Path, default=config.VAL_DIR / "videos")
    parser.add_argument("--labels", type=Path, default=config.VAL_DIR / "labels")
    parser.add_argument("--train-dir", type=Path, default=config.TRAIN_DIR)
    parser.add_argument("--stride-sec", type=float, default=None, help="Stride temporale (default 3.2s; prova 1.6s per overlap 50%)")
    parser.add_argument("--out-dir", type=Path, default=Path("results_ensemble_v2"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    n_models = len(args.weights)
    if n_models not in (2, 3):
        raise ValueError(f"Specifica 2 o 3 checkpoint in --weights (ricevuti {n_models}).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_paths: list[Path] = list(args.weights)
    names = [wp.stem for wp in weight_paths]
    print(f"Device: {device} | Modelli ({n_models}): " + ", ".join(str(wp) for wp in weight_paths))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    loaded = [load_checkpoint(wp, device=device) for wp in weight_paths]

    # 1) Holdout interno di dataset/train/ (80 video)
    all_train_recs = load_video_records(args.train_dir)
    _, holdout_recs = split_records_stratified(
        all_train_recs, holdout_frac=config.HOLDOUT_FRAC, seed=config.SEED
    )
    holdout_paths = [r.video_path for r in holdout_recs]
    holdout_gt_all = ev.load_ground_truth(str(args.train_dir / "labels"))
    holdout_gt = {r.stem: holdout_gt_all[r.stem] for r in holdout_recs}

    print(f"\n[1/2] Estrazione su HOLDOUT ({len(holdout_paths)} video di train/)...")
    hold_maps: list[dict[str, list[tuple[float, float, float]]]] = []
    for name, (model, meta) in zip(names, loaded):
        print(f"  -> {name}...")
        hold_maps.append(_extract_model_chunks(holdout_paths, model, meta, device, stride_sec=args.stride_sec))
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

    print("\n--- RISULTATI SU HOLDOUT (80 video — qui si sceglie la config!) ---")
    hold_singles: dict[str, dict[str, Any]] = {}
    for name, hmap in zip(names, hold_maps):
        m_h = _score_chunks(hmap, holdout_gt, 0.50, gpu_gib=peak_gib)
        hold_singles[name] = m_h
        print(_fmt_row(f"{name} (thr=0.50)", m_h))

    weight_grid = _generate_weight_grid(n_models)
    candidates: list[tuple[tuple[tuple[float, ...], float], dict[str, Any]]] = []
    for w_tuple in weight_grid:
        hold_ens = _blend_chunks_multi(hold_maps, w_tuple)
        for thr in (0.45, 0.50, 0.55):
            m_ens = _score_chunks(hold_ens, holdout_gt, thr, gpu_gib=peak_gib)
            candidates.append(((w_tuple, thr), m_ens))

    candidates_sorted = sorted(
        candidates,
        key=lambda item: (item[1]["f1"], -(item[1]["delay_abs_mean"] or 99.0)),
        reverse=True,
    )
    show_n = len(candidates_sorted) if n_models == 2 else min(12, len(candidates_sorted))
    if n_models == 3:
        print(f"\n  (Top {show_n} combinazioni su {len(candidates_sorted)} testate sull'holdout):")
    for (w_tuple, thr), m_ens in candidates_sorted[:show_n]:
        label = f"ENS {_fmt_weights(w_tuple)} thr={thr:.2f}"
        print(_fmt_row(label, m_ens))

    (best_w, best_thr), best_hold_m = candidates_sorted[0]
    best_w_str = ", ".join(f"{w:.3f}" for w in best_w)
    print(
        f"\n=> Miglior Ensemble su HOLDOUT (globale): w=({best_w_str}) "
        f"thr={best_thr:.2f} | Holdout F1={best_hold_m['f1']:.4f}"
    )

    cands_050 = [c for c in candidates_sorted if abs(c[0][1] - 0.50) < 1e-6]
    (best_w050, _), best_hold_m050 = cands_050[0]
    if abs(best_thr - 0.50) > 1e-6:
        best_w050_str = ", ".join(f"{w:.3f}" for w in best_w050)
        print(
            f"=> Miglior Ensemble su HOLDOUT (@thr=0.50): w=({best_w050_str}) "
            f"thr=0.50 | Holdout F1={best_hold_m050['f1']:.4f}"
        )

    # 2) Verifica pulita su dataset/val/ (100 video)
    val_paths = sorted(p for p in args.videos.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    val_gt = ev.load_ground_truth(str(args.labels))

    print(f"\n[2/2] Verifica pulita su VAL ({len(val_paths)} video)...")
    val_maps: list[dict[str, list[tuple[float, float, float]]]] = []
    for name, (model, meta) in zip(names, loaded):
        print(f"  -> {name}...")
        val_maps.append(_extract_model_chunks(val_paths, model, meta, device, stride_sec=args.stride_sec))
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

    equal_w = tuple(1.0 / n_models for _ in range(n_models))
    val_ens_eq = _blend_chunks_multi(val_maps, equal_w)
    val_ens_best = _blend_chunks_multi(val_maps, best_w)
    val_ens_best050 = _blend_chunks_multi(val_maps, best_w050)

    val_singles: dict[str, dict[str, Any]] = {}
    for name, vmap in zip(names, val_maps):
        val_singles[name] = _score_chunks(vmap, val_gt, 0.50, gpu_gib=peak_gib)
    m_veq = _score_chunks(val_ens_eq, val_gt, 0.50, gpu_gib=peak_gib)
    m_vbest050 = _score_chunks(val_ens_best050, val_gt, 0.50, gpu_gib=peak_gib)
    m_vbest = _score_chunks(val_ens_best, val_gt, best_thr, gpu_gib=peak_gib, write_dir=args.out_dir)

    print("\n--- VERIFICA PULITA SU VAL (100 video) ---")
    for name, m_v in val_singles.items():
        print(_fmt_row(f"{name} (thr=0.50)", m_v))
    print(_fmt_row(f"ENS {_fmt_weights(equal_w)} (thr=0.50)", m_veq))
    if abs(best_thr - 0.50) > 1e-6:
        print(_fmt_row(f"ENS hold-best050 ({_fmt_weights(best_w050)} @0.50)", m_vbest050))
    print(_fmt_row(f"ENS holdout-best ({_fmt_weights(best_w)} @{best_thr:.2f})", m_vbest))

    # Comando pronto per test.py
    w_cli = " ".join(str(wp) for wp in weight_paths)
    ew_cli = " ".join(f"{w:.3f}" for w in best_w)
    print(
        f"\nComando test.py equivalente:\n"
        f"  python test.py --videos {args.videos} --results {args.out_dir}_cli "
        f"--weights {w_cli} --ensemble-weights {ew_cli} --threshold {best_thr:.2f}"
    )

    summary = {
        "weights": [str(wp) for wp in weight_paths],
        "holdout_best_cfg": {"ensemble_weights": list(best_w), "threshold": best_thr},
        "peak_gpu_gib": peak_gib,
        "holdout": {"singles": hold_singles, "ensemble_best": best_hold_m},
        "val": {
            "singles": val_singles,
            "ensemble_equal_thr050": m_veq,
            "ensemble_holdout_best": m_vbest,
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ensemble_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nPredizioni e report salvati in: {args.out_dir}")


if __name__ == "__main__":
    main()
