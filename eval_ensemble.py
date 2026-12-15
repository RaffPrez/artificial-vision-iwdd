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
from typing import Any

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


def _blend_chunks(
    chunks_a: dict[str, list[tuple[float, float, float]]],
    chunks_b: dict[str, list[tuple[float, float, float]]],
    w_a: float,
    w_b: float,
) -> dict[str, list[tuple[float, float, float]]]:
    """Combina gli score chunk-per-chunk di due modelli (media pesata causale)."""
    tot = w_a + w_b
    wa, wb = w_a / tot, w_b / tot
    blended: dict[str, list[tuple[float, float, float]]] = {}
    for stem, list_a in chunks_a.items():
        list_b = chunks_b[stem]
        n = min(len(list_a), len(list_b))
        blended[stem] = [
            (list_a[i][0], list_a[i][1], wa * list_a[i][2] + wb * list_b[i][2])
            for i in range(n)
        ]
    return blended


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


def _blend_many_chunks(
    chunks_list: list[dict[str, list[tuple[float, float, float]]]],
    weights: list[float],
) -> dict[str, list[tuple[float, float, float]]]:
    """Combina gli score chunk-per-chunk di N modelli (media pesata causale)."""
    tot = sum(weights) or 1.0
    norm_w = [w / tot for w in weights]
    blended: dict[str, list[tuple[float, float, float]]] = {}
    for stem, list_0 in chunks_list[0].items():
        n = min(len(c[stem]) for c in chunks_list)
        blended[stem] = [
            (
                list_0[i][0],
                list_0[i][1],
                sum(w * c[stem][i][2] for w, c in zip(norm_w, chunks_list)),
            )
            for i in range(n)
        ]
    return blended


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valutazione Holdout-first di singoli modelli (es. fusion) ed Ensemble")
    parser.add_argument(
        "--weights",
        type=Path,
        nargs="+",
        required=True,
        help="Uno o piu' checkpoint action (.pt), es: weights/dual_fusion_v2.pt oppure weights/s3d_v2.pt weights/r2plus1d_v2.pt",
    )
    parser.add_argument("--videos", type=Path, default=config.VAL_DIR / "videos")
    parser.add_argument("--labels", type=Path, default=config.VAL_DIR / "labels")
    parser.add_argument("--train-dir", type=Path, default=config.TRAIN_DIR)
    parser.add_argument("--stride-sec", type=float, default=None, help="Stride temporale (default 3.2s; prova 1.6s per overlap 50%)")
    parser.add_argument("--out-dir", type=Path, default=Path("results_ensemble_v2"))
    return parser.parse_args()


def _main_single(args: argparse.Namespace, device: torch.device) -> None:
    """Valutazione Holdout-first per singolo modello (es. dual_s3d_r2p1d)."""
    wp = args.weights[0]
    name = wp.stem
    print(f"Device: {device} | Modello singolo: {wp}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model, meta = load_checkpoint(wp, device=device)

    all_train_recs = load_video_records(args.train_dir)
    _, holdout_recs = split_records_stratified(
        all_train_recs, holdout_frac=config.HOLDOUT_FRAC, seed=config.SEED
    )
    holdout_paths = [r.video_path for r in holdout_recs]
    holdout_gt_all = ev.load_ground_truth(str(args.train_dir / "labels"))
    holdout_gt = {r.stem: holdout_gt_all[r.stem] for r in holdout_recs}

    print(f"\n[1/2] Estrazione su HOLDOUT ({len(holdout_paths)} video di train/)...")
    hold_chunks = _extract_model_chunks(holdout_paths, model, meta, device, stride_sec=args.stride_sec)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

    print("\n--- RISULTATI SU HOLDOUT (80 video — qui si sceglie la soglia!) ---")
    candidates: list[tuple[float, dict[str, Any]]] = []
    for thr in (0.45, 0.50, 0.55):
        m_h = _score_chunks(hold_chunks, holdout_gt, thr, gpu_gib=peak_gib)
        print(_fmt_row(f"{name} (thr={thr:.2f})", m_h))
        candidates.append((thr, m_h))

    best_thr, best_hold_m = max(
        candidates,
        key=lambda item: (item[1]["f1"], -(item[1]["delay_abs_mean"] or 99.0), -abs(item[0] - 0.50)),
    )
    print(f"\n=> Miglior soglia su HOLDOUT: thr={best_thr:.2f} | Holdout F1={best_hold_m['f1']:.4f}")

    val_paths = sorted(p for p in args.videos.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    val_gt = ev.load_ground_truth(str(args.labels))

    print(f"\n[2/2] Verifica pulita su VAL ({len(val_paths)} video)...")
    val_chunks = _extract_model_chunks(val_paths, model, meta, device, stride_sec=args.stride_sec)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

    m_v50 = _score_chunks(val_chunks, val_gt, 0.50, gpu_gib=peak_gib)
    m_vbest = _score_chunks(val_chunks, val_gt, best_thr, gpu_gib=peak_gib, write_dir=args.out_dir)

    print("\n--- VERIFICA PULITA SU VAL (100 video) ---")
    print(_fmt_row(f"{name} (thr=0.50)", m_v50))
    if best_thr != 0.50:
        print(_fmt_row(f"{name} (holdout-best @{best_thr:.2f})", m_vbest))

    summary = {
        "weights": [str(wp)],
        "holdout_best_cfg": {"threshold": best_thr},
        "peak_gpu_gib": peak_gib,
        "holdout": {"best": best_hold_m},
        "val": {"thr_050": m_v50, "holdout_best": m_vbest},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ensemble_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nPredizioni e report salvati in: {args.out_dir}")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if len(args.weights) == 1:
        _main_single(args, device)
        return

    if len(args.weights) > 2:
        # Ensemble generico a N>=3 modelli (pesi uguali, soglia scelta su holdout)
        names = [w.stem for w in args.weights]
        print(f"Device: {device} | Ensemble ({len(args.weights)} modelli): {', '.join(str(w) for w in args.weights)}")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        loaded = [load_checkpoint(w, device=device) for w in args.weights]

        all_train_recs = load_video_records(args.train_dir)
        _, holdout_recs = split_records_stratified(
            all_train_recs, holdout_frac=config.HOLDOUT_FRAC, seed=config.SEED
        )
        holdout_paths = [r.video_path for r in holdout_recs]
        holdout_gt_all = ev.load_ground_truth(str(args.train_dir / "labels"))
        holdout_gt = {r.stem: holdout_gt_all[r.stem] for r in holdout_recs}

        print(f"\n[1/2] Estrazione su HOLDOUT ({len(holdout_paths)} video di train/)...")
        hold_list = []
        for nm, (m, m_meta) in zip(names, loaded):
            print(f"  -> {nm}...")
            hold_list.append(_extract_model_chunks(holdout_paths, m, m_meta, device, stride_sec=args.stride_sec))
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

        eq_w = [1.0] * len(loaded)
        hold_ens = _blend_many_chunks(hold_list, eq_w)
        print("\n--- RISULTATI SU HOLDOUT (80 video) ---")
        for nm, h_ch in zip(names, hold_list):
            print(_fmt_row(f"{nm} (thr=0.50)", _score_chunks(h_ch, holdout_gt, 0.50, gpu_gib=peak_gib)))
        cands = []
        for thr in (0.45, 0.50, 0.55):
            m_e = _score_chunks(hold_ens, holdout_gt, thr, gpu_gib=peak_gib)
            print(_fmt_row(f"ENS-{len(loaded)} eq thr={thr:.2f}", m_e))
            cands.append((thr, m_e))
        best_thr, best_hold_m = max(cands, key=lambda item: (item[1]["f1"], -(item[1]["delay_abs_mean"] or 99.0)))

        val_paths = sorted(p for p in args.videos.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
        val_gt = ev.load_ground_truth(str(args.labels))
        print(f"\n[2/2] Verifica pulita su VAL ({len(val_paths)} video)...")
        val_list = []
        for nm, (m, m_meta) in zip(names, loaded):
            print(f"  -> {nm}...")
            val_list.append(_extract_model_chunks(val_paths, m, m_meta, device, stride_sec=args.stride_sec))
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None
        val_ens = _blend_many_chunks(val_list, eq_w)
        m_vbest = _score_chunks(val_ens, val_gt, best_thr, gpu_gib=peak_gib, write_dir=args.out_dir)
        print("\n--- VERIFICA PULITA SU VAL (100 video) ---")
        print(_fmt_row(f"ENS-{len(loaded)} holdout-best @{best_thr:.2f}", m_vbest))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "ensemble_report.json").write_text(
            json.dumps(
                {
                    "weights": [str(w) for w in args.weights],
                    "holdout_best_cfg": {"weights": eq_w, "threshold": best_thr},
                    "peak_gpu_gib": peak_gib,
                    "holdout": {"ensemble_best": best_hold_m},
                    "val": {"ensemble_holdout_best": m_vbest},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return

    wp_a, wp_b = args.weights
    name_a, name_b = wp_a.stem, wp_b.stem
    print(f"Device: {device} | Modello A: {wp_a} | Modello B: {wp_b}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model_a, meta_a = load_checkpoint(wp_a, device=device)
    model_b, meta_b = load_checkpoint(wp_b, device=device)

    # 1) Holdout interno di dataset/train/ (80 video)
    all_train_recs = load_video_records(args.train_dir)
    _, holdout_recs = split_records_stratified(
        all_train_recs, holdout_frac=config.HOLDOUT_FRAC, seed=config.SEED
    )
    holdout_paths = [r.video_path for r in holdout_recs]
    holdout_gt_all = ev.load_ground_truth(str(args.train_dir / "labels"))
    holdout_gt = {r.stem: holdout_gt_all[r.stem] for r in holdout_recs}

    print(f"\n[1/2] Estrazione su HOLDOUT ({len(holdout_paths)} video di train/)...")
    print(f"  -> {name_a}...")
    hold_a = _extract_model_chunks(holdout_paths, model_a, meta_a, device, stride_sec=args.stride_sec)
    print(f"  -> {name_b}...")
    hold_b = _extract_model_chunks(holdout_paths, model_b, meta_b, device, stride_sec=args.stride_sec)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

    print("\n--- RISULTATI SU HOLDOUT (80 video — qui si sceglie la config!) ---")
    m_ha = _score_chunks(hold_a, holdout_gt, 0.50, gpu_gib=peak_gib)
    m_hb = _score_chunks(hold_b, holdout_gt, 0.50, gpu_gib=peak_gib)
    print(_fmt_row(f"{name_a} (thr=0.50)", m_ha))
    print(_fmt_row(f"{name_b} (thr=0.50)", m_hb))

    candidates: list[tuple[tuple[float, float, float], dict[str, Any]]] = []
    for wa, wb in ((0.5, 0.5), (0.6, 0.4), (0.4, 0.6)):
        hold_ens = _blend_chunks(hold_a, hold_b, wa, wb)
        for thr in (0.45, 0.50, 0.55):
            m_ens = _score_chunks(hold_ens, holdout_gt, thr, gpu_gib=peak_gib)
            label = f"ENS {int(wa*100)}/{int(wb*100)} thr={thr:.2f}"
            print(_fmt_row(label, m_ens))
            candidates.append(((wa, wb, thr), m_ens))

    best_cfg, best_hold_m = max(
        candidates,
        key=lambda item: (item[1]["f1"], -(item[1]["delay_abs_mean"] or 99.0)),
    )
    best_wa, best_wb, best_thr = best_cfg
    print(
        f"\n=> Miglior Ensemble su HOLDOUT: w=({best_wa:.1f}, {best_wb:.1f}) "
        f"thr={best_thr:.2f} | Holdout F1={best_hold_m['f1']:.4f}"
    )

    # 2) Verifica pulita su dataset/val/ (100 video)
    val_paths = sorted(p for p in args.videos.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    val_gt = ev.load_ground_truth(str(args.labels))

    print(f"\n[2/2] Verifica pulita su VAL ({len(val_paths)} video)...")
    print(f"  -> {name_a}...")
    val_a = _extract_model_chunks(val_paths, model_a, meta_a, device, stride_sec=args.stride_sec)
    print(f"  -> {name_b}...")
    val_b = _extract_model_chunks(val_paths, model_b, meta_b, device, stride_sec=args.stride_sec)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None

    val_ens_50 = _blend_chunks(val_a, val_b, 0.5, 0.5)
    val_ens_best = _blend_chunks(val_a, val_b, best_wa, best_wb)

    m_va = _score_chunks(val_a, val_gt, 0.50, gpu_gib=peak_gib)
    m_vb = _score_chunks(val_b, val_gt, 0.50, gpu_gib=peak_gib)
    m_v50 = _score_chunks(val_ens_50, val_gt, 0.50, gpu_gib=peak_gib)
    m_vbest = _score_chunks(val_ens_best, val_gt, best_thr, gpu_gib=peak_gib, write_dir=args.out_dir)

    print("\n--- VERIFICA PULITA SU VAL (100 video) ---")
    print(_fmt_row(f"{name_a} (thr=0.50)", m_va))
    print(_fmt_row(f"{name_b} (thr=0.50)", m_vb))
    print(_fmt_row("ENS 50/50 (thr=0.50)", m_v50))
    print(_fmt_row(f"ENS holdout-best ({int(best_wa*100)}/{int(best_wb*100)} @{best_thr:.2f})", m_vbest))

    summary = {
        "weights": [str(wp_a), str(wp_b)],
        "holdout_best_cfg": {"w_a": best_wa, "w_b": best_wb, "threshold": best_thr},
        "peak_gpu_gib": peak_gib,
        "holdout": {"model_a": m_ha, "model_b": m_hb, "ensemble_best": best_hold_m},
        "val": {
            "model_a": m_va,
            "model_b": m_vb,
            "ensemble_50_50_thr050": m_v50,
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
