"""Valutazione pulita (Holdout-first) di singoli modelli ed Ensemble (2+ modelli) su MIVIA-IWDD-500.

Estrae gli score chunk-per-chunk una sola volta per modello sia sull'holdout interno
di dataset/train/ (80 video) sia su dataset/val/ (100 video), sceglie pesi e soglia
SOLO sull'holdout (zero overfitting su val/) e stampa il confronto completo con VRAM.

Uso (2 o 3+ modelli):
    python eval_ensemble.py \
      --weights weights/s3d_v2.pt weights/r2plus1d_v2.pt weights/mvit_v2.pt \
      --videos dataset/val/videos \
      --labels dataset/val/labels \
      --out-dir results_ensemble_3m_tuned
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
from src.model import load_checkpoint
from src.postprocess import OnlineDumpingPostprocessor
from test import analyze_video_streaming

ChunkMap = dict[str, list[tuple[float, float, float]]]


def _extract_model_chunks(
    video_paths: list[Path],
    model: torch.nn.Module,
    meta: dict[str, Any],
    device: torch.device,
    stride_sec: float | None = None,
) -> ChunkMap:
    """Restituisce {stem: [(t_start, t_end, raw_prob), ...]} per tutti i video."""
    out: ChunkMap = {}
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


def _generate_weight_grid(
    n_models: int,
    step: float = 0.1,
    min_active: int = 2,
) -> list[tuple[float, ...]]:
    """Genera combinazioni di pesi normalizzate su griglia discreta (somma = 1.0)."""
    if n_models < 2:
        raise ValueError(f"Servono almeno 2 modelli per l'ensemble, ricevuti {n_models}.")
    units = int(round(1.0 / step))
    if units < n_models or abs(units * step - 1.0) > 1e-6:
        raise ValueError(f"--weight-step ({step}) deve dividere esattamente 1.0 (es. 0.1, 0.05, 0.2).")

    results: list[tuple[float, ...]] = []

    def _rec(idx: int, remaining: int, current: list[int]) -> None:
        if idx == n_models - 1:
            combo = current + [remaining]
            active = sum(1 for u in combo if u > 0)
            if active >= min_active:
                results.append(tuple(round(u / units, 4) for u in combo))
            return
        for u in range(remaining + 1):
            current.append(u)
            _rec(idx + 1, remaining - u, current)
            current.pop()

    _rec(0, units, [])
    return results


def _blend_chunks_multi(
    chunks_list: list[ChunkMap],
    weights: tuple[float, ...] | list[float],
) -> ChunkMap:
    """Combina gli score chunk-per-chunk di N modelli (media pesata causale)."""
    if len(chunks_list) != len(weights):
        raise ValueError("chunks_list e weights devono avere la stessa lunghezza.")
    tot = sum(max(0.0, float(w)) for w in weights)
    if tot <= 0.0:
        raise ValueError("La somma dei pesi deve essere > 0.")
    norm_w = [max(0.0, float(w)) / tot for w in weights]

    blended: ChunkMap = {}
    first = chunks_list[0]
    for stem, ref_chunks in first.items():
        per_model = [cm[stem] for cm in chunks_list]
        n = min(len(c) for c in per_model)
        blended[stem] = [
            (
                ref_chunks[i][0],
                ref_chunks[i][1],
                sum(norm_w[m_idx] * per_model[m_idx][i][2] for m_idx in range(len(chunks_list))),
            )
            for i in range(n)
        ]
    return blended


def _score_chunks(
    video_chunks: ChunkMap,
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


def _fmt_weights(weights: tuple[float, ...] | list[float]) -> str:
    return "/".join(str(int(round(w * 100))) for w in weights)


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
        f"{name:<36} | F1={m['f1']:.4f} | P={m['precision']:.3f} R={m['recall']:.3f} | "
        f"D={d_str:<7} | stR={st_r:.3f} dyR={dy_r:.3f} | "
        f"day={day_f1:.3f} night={night_f1:.3f} | e={early} fa={fa} m={missed} | {vram}"
    )


def _selection_key(weights: tuple[float, ...], thr: float, metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    """Chiave di selezione su holdout: F1, poi minor delay, poi pesi bilanciati e thr vicino a 0.50."""
    n = len(weights)
    balance_score = -sum((w - 1.0 / n) ** 2 for w in weights)
    thr_score = -abs(thr - 0.50)
    return (
        round(metrics["f1"], 6),
        -(metrics["delay_abs_mean"] or 99.0),
        round(balance_score, 6),
        round(thr_score, 6),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valutazione Holdout-first di singoli modelli ed Ensemble (2+ modelli)")
    parser.add_argument(
        "--weights",
        type=Path,
        nargs="+",
        required=True,
        help="Due o piu' checkpoint action (.pt), es: weights/s3d_v2.pt weights/r2plus1d_v2.pt weights/mvit_v2.pt",
    )
    parser.add_argument("--videos", type=Path, default=config.VAL_DIR / "videos")
    parser.add_argument("--labels", type=Path, default=config.VAL_DIR / "labels")
    parser.add_argument("--train-dir", type=Path, default=config.TRAIN_DIR)
    parser.add_argument("--stride-sec", type=float, default=None, help="Stride temporale (default 3.2s)")
    parser.add_argument(
        "--weight-step",
        type=float,
        default=0.1,
        help="Passo griglia pesi su holdout (default 0.1 = passi del 10%%)",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.45, 0.50, 0.55],
        help="Soglie prudenti da testare su holdout (default: 0.45 0.50 0.55)",
    )
    parser.add_argument(
        "--scores-json",
        type=Path,
        default=None,
        help="File chunk_scores.json pre-estratto per ripetere lo sweep pesi in pochi secondi",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results_ensemble_v2"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.weights) < 2:
        raise ValueError(f"Servono almeno 2 checkpoint in --weights, ricevuti {len(args.weights)}.")

    names = [wp.stem for wp in args.weights]
    n_models = len(names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Modelli ({n_models}): " + ", ".join(str(wp) for wp in args.weights))

    all_train_recs = load_video_records(args.train_dir)
    _, holdout_recs = split_records_stratified(
        all_train_recs, holdout_frac=config.HOLDOUT_FRAC, seed=config.SEED
    )
    holdout_paths = [r.video_path for r in holdout_recs]
    holdout_gt_all = ev.load_ground_truth(str(args.train_dir / "labels"))
    holdout_gt = {r.stem: holdout_gt_all[r.stem] for r in holdout_recs}

    val_paths = sorted(p for p in args.videos.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    val_gt = ev.load_ground_truth(str(args.labels))

    if args.scores_json is not None and args.scores_json.is_file():
        print(f"\nCarico score pre-estratti da: {args.scores_json}")
        cached = json.loads(args.scores_json.read_text(encoding="utf-8"))
        hold_chunks_list = [cached["holdout"][n] for n in names]
        val_chunks_list = [cached["val"][n] for n in names]
        peak_gib_hold = cached.get("peak_gpu_gib_holdout")
        peak_gib_val = cached.get("peak_gpu_gib_val")
    else:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        loaded = [load_checkpoint(wp, device=device) for wp in args.weights]

        print(f"\n[1/2] Estrazione su HOLDOUT ({len(holdout_paths)} video di train/)...")
        hold_chunks_list: list[ChunkMap] = []
        for name, (mod, meta) in zip(names, loaded):
            print(f"  -> {name}...")
            hold_chunks_list.append(
                _extract_model_chunks(holdout_paths, mod, meta, device, stride_sec=args.stride_sec)
            )
        peak_gib_hold = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

        print(f"\n[2/2] Estrazione su VAL ({len(val_paths)} video)...")
        val_chunks_list: list[ChunkMap] = []
        for name, (mod, meta) in zip(names, loaded):
            print(f"  -> {name}...")
            val_chunks_list.append(
                _extract_model_chunks(val_paths, mod, meta, device, stride_sec=args.stride_sec)
            )
        peak_gib_val = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

        args.out_dir.mkdir(parents=True, exist_ok=True)
        scores_payload = {
            "weights": [str(wp) for wp in args.weights],
            "model_names": names,
            "peak_gpu_gib_holdout": peak_gib_hold,
            "peak_gpu_gib_val": peak_gib_val,
            "holdout": dict(zip(names, hold_chunks_list)),
            "val": dict(zip(names, val_chunks_list)),
        }
        (args.out_dir / "chunk_scores.json").write_text(
            json.dumps(scores_payload), encoding="utf-8"
        )
        print(f"  Score chunk salvati in: {args.out_dir / 'chunk_scores.json'}")

    print("\n--- SINGOLI MODELLI SU HOLDOUT (80 video) ---")
    hold_singles: dict[str, dict[str, Any]] = {}
    for name, h_chunks in zip(names, hold_chunks_list):
        m_h = _score_chunks(h_chunks, holdout_gt, 0.50, gpu_gib=peak_gib_hold)
        hold_singles[name] = m_h
        print(_fmt_row(f"{name} (thr=0.50)", m_h))

    weight_grid = _generate_weight_grid(n_models, step=args.weight_step, min_active=2)
    equal_w = tuple(round(1.0 / n_models, 4) for _ in range(n_models))
    if all(abs(sum((w - ew) ** 2 for w, ew in zip(cand, equal_w))) > 1e-6 for cand in weight_grid):
        weight_grid = [equal_w] + weight_grid

    candidates: list[tuple[tuple[float, ...], float, dict[str, Any]]] = []
    for w_vec in weight_grid:
        hold_ens = _blend_chunks_multi(hold_chunks_list, w_vec)
        for thr in args.thresholds:
            m_ens = _score_chunks(hold_ens, holdout_gt, float(thr), gpu_gib=peak_gib_hold)
            candidates.append((w_vec, float(thr), m_ens))

    candidates.sort(key=lambda item: _selection_key(item[0], item[1], item[2]), reverse=True)

    print(f"\n--- TOP 10 ENSEMBLE SU HOLDOUT ({len(candidates)} config testate) ---")
    for w_vec, thr, m_ens in candidates[:10]:
        print(_fmt_row(f"ENS {_fmt_weights(w_vec)} thr={thr:.2f}", m_ens))

    best_w, best_thr, best_hold_m = candidates[0]
    print(
        f"\n=> Miglior Ensemble su HOLDOUT: weights={list(best_w)} "
        f"thr={best_thr:.2f} | Holdout F1={best_hold_m['f1']:.4f}"
    )

    # Verifica anche il miglior trio strettamente positivo (tutti i modelli con peso > 0)
    strict_candidates = [c for c in candidates if all(w > 0.0 for w in c[0])]
    strict_best = strict_candidates[0] if strict_candidates else None
    if strict_best is not None and strict_best[0] != best_w:
        sw, sthr, sm = strict_best
        print(
            f"=> Miglior Trio completo (tutti >0) su HOLDOUT: weights={list(sw)} "
            f"thr={sthr:.2f} | Holdout F1={sm['f1']:.4f}"
        )

    # Verifica pulita una tantum su dataset/val/
    print("\n--- VERIFICA PULITA SU VAL (100 video) ---")
    val_singles: dict[str, dict[str, Any]] = {}
    for name, v_chunks in zip(names, val_chunks_list):
        m_v = _score_chunks(v_chunks, val_gt, 0.50, gpu_gib=peak_gib_val)
        val_singles[name] = m_v
        print(_fmt_row(f"{name} (thr=0.50)", m_v))

    val_eq = _blend_chunks_multi(val_chunks_list, equal_w)
    m_veq = _score_chunks(val_eq, val_gt, 0.50, gpu_gib=peak_gib_val)
    print(_fmt_row(f"ENS equal ({_fmt_weights(equal_w)} @0.50)", m_veq))

    val_best = _blend_chunks_multi(val_chunks_list, best_w)
    m_vbest = _score_chunks(val_best, val_gt, best_thr, gpu_gib=peak_gib_val, write_dir=args.out_dir)
    print(_fmt_row(f"ENS best ({_fmt_weights(best_w)} @{best_thr:.2f})", m_vbest))

    m_vtrio = None
    if strict_best is not None and strict_best[0] != best_w:
        sw, sthr, _ = strict_best
        val_trio = _blend_chunks_multi(val_chunks_list, sw)
        m_vtrio = _score_chunks(
            val_trio, val_gt, sthr, gpu_gib=peak_gib_val, write_dir=args.out_dir / "trio_best"
        )
        print(_fmt_row(f"ENS trio ({_fmt_weights(sw)} @{sthr:.2f})", m_vtrio))

    summary: dict[str, Any] = {
        "weights": [str(wp) for wp in args.weights],
        "model_names": names,
        "holdout_best_cfg": {"weights": dict(zip(names, best_w)), "threshold": best_thr},
        "peak_gpu_gib": peak_gib_val,
        "holdout": {
            "models": hold_singles,
            "ensemble_best": best_hold_m,
            "top_5": [
                {"weights": dict(zip(names, w)), "threshold": t, "f1": m["f1"], "delay": m["delay_abs_mean"]}
                for w, t, m in candidates[:5]
            ],
        },
        "val": {
            "models": val_singles,
            "ensemble_equal_thr050": m_veq,
            "ensemble_holdout_best": m_vbest,
        },
    }
    if strict_best is not None and m_vtrio is not None:
        summary["holdout"]["ensemble_trio_best"] = strict_best[2]
        summary["val"]["ensemble_trio_best"] = m_vtrio
        summary["holdout_trio_best_cfg"] = {
            "weights": dict(zip(names, strict_best[0])),
            "threshold": strict_best[1],
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ensemble_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nPredizioni e report salvati in: {args.out_dir}")


if __name__ == "__main__":
    main()
