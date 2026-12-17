"""Diagnostica rapida (~10s) su cache oof_features.pt SOLO su dataset/train/ (val/ intoccato).

Valuta in 5-fold CV senza alcuna ri-estrazione:
  (A) Testa temporale causale ultra-leggera da 6 parametri SOLO sui logit (impossibile da overfittare);
  (B) Punteggio del Teacher OOF a 2 modelli (es. s3d_v3_ema + r2plus1d_v3_ema) sui 400 video,
      per decidere se conviene distillarlo in 1 solo modello (Passo 4).

Uso (Colab):
    python -u eval_oof_checks.py --cv-dirs results_cv/s3d_v3_ema results_cv/r2plus1d_v3_ema
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

import config
import eval as ev
from eval_ensemble import _blend_chunks_multi
from run_cv import _metrics, _row, bootstrap_f1_ci, evaluate_pooled, make_stratified_folds
from run_temporal_cv import _print_comparison_block, build_video_targets, compute_temporal_loss
from src.dataset import VideoRecord, _limit_records_balanced, load_video_records
from train import set_seed

Chunks = dict[str, list[tuple[float, float, float]]]


class ScalarCausalCalibrator(nn.Module):
    """Testa causale da 6 parametri sui soli logit: [z_t, dz_mean, dz_prev, z_prev_max, is_first]."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(5, 1)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]]))
            self.linear.bias.zero_()

    def build_features(self, base_logits: torch.Tensor) -> torch.Tensor:
        """Costruisce la matrice causale (T, 5) dai logit base (T,)."""
        z = base_logits.reshape(-1)
        seq_len = z.shape[0]
        if seq_len == 0:
            return torch.zeros((0, 5), device=z.device, dtype=z.dtype)

        if seq_len > 1:
            denom = torch.arange(1, seq_len, device=z.device, dtype=z.dtype)
            z_cumsum = torch.cumsum(z, dim=0)
            z_prev_mean = torch.cat([z[:1], z_cumsum[:-1] / denom], dim=0)
            z_prev = torch.cat([z[:1], z[:-1]], dim=0)
            z_cummax, _ = torch.cummax(z, dim=0)
            z_prev_max = torch.cat([z[:1], z_cummax[:-1]], dim=0)
        else:
            z_prev_mean = z
            z_prev = z
            z_prev_max = z

        dz_mean = z - z_prev_mean
        dz_prev = z - z_prev
        is_first = torch.zeros_like(z)
        is_first[0] = 1.0
        return torch.stack([z, dz_mean, dz_prev, z_prev_max, is_first], dim=-1)

    def forward(self, base_logits: torch.Tensor) -> torch.Tensor:
        x = self.build_features(base_logits)
        return self.linear(x)


def _train_scalar_fold(
    fold_idx: int,
    train_items: list[dict[str, Any]],
    args: argparse.Namespace,
) -> ScalarCausalCalibrator:
    set_seed(args.seed + 200 + fold_idx)
    rng = random.Random(args.seed + 200 + fold_idx)

    cal = ScalarCausalCalibrator()
    opt = torch.optim.AdamW(cal.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    for _ in range(args.epochs):
        cal.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            opt.zero_grad(set_to_none=True)
            losses = [
                compute_temporal_loss(
                    cal(train_items[i]["base_logits"]),
                    train_items[i]["targets"],
                    train_items[i]["weights"],
                    train_items[i]["early_mask"],
                    is_positive=bool(train_items[i]["is_positive"]),
                    label_smoothing=args.label_smoothing,
                    max_loss_weight=args.max_loss_weight,
                )
                for i in batch_idx
            ]
            torch.stack(losses).mean().backward()
            opt.step()
        sched.step()

    cal.eval()
    return cal


def run_scalar_temporal_cv(
    cv_dir: Path,
    records: Sequence[VideoRecord],
    args: argparse.Namespace,
) -> tuple[Chunks, Chunks, dict[str, int], dict[str, Any]]:
    """Esegue 5-fold CV di ScalarCausalCalibrator sulla cache oof_features.pt di una cartella CV."""
    cache_path = cv_dir / "oof_features.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Cache '{cache_path}' mancante. Esegui prima `python run_temporal_cv.py --cv-dir {cv_dir}`."
        )

    feat_map = torch.load(cache_path, map_location="cpu", weights_only=False)
    rec_by_stem = {r.stem: r for r in records}
    sample_item = next(iter(feat_map.values()))
    model_name = str(sample_item.get("model_name", cv_dir.name))

    seq_items: dict[str, dict[str, Any]] = {}
    fold_of: dict[str, int] = {}
    base_chunks: Chunks = {}
    for stem, item in feat_map.items():
        if stem not in rec_by_stem:
            continue
        rec = rec_by_stem[stem]
        t_starts = list(item["t_starts"])
        t_ends = list(item["t_ends"])
        targets, weights, early_mask = build_video_targets(
            rec, t_starts, t_ends, pos_weight=args.pos_weight, early_weight=args.early_weight
        )
        fold_k = int(item["fold"])
        fold_of[stem] = fold_k
        base_logits = item["base_logits"].to(dtype=torch.float32).reshape(-1)
        seq_items[stem] = {
            "stem": stem,
            "fold": fold_k,
            "is_positive": rec.is_positive,
            "base_logits": base_logits,
            "t_starts": t_starts,
            "t_ends": t_ends,
            "targets": targets,
            "weights": weights,
            "early_mask": early_mask,
        }
        base_probs = torch.sigmoid(base_logits).tolist()
        base_chunks[stem] = [
            (float(ts), float(te), float(p)) for ts, te, p in zip(t_starts, t_ends, base_probs)
        ]

    scalar_chunks: Chunks = {}
    learned_vecs: list[np.ndarray] = []
    for k in range(args.folds):
        tr_items = [it for it in seq_items.values() if it["fold"] != k]
        ev_items = [it for it in seq_items.values() if it["fold"] == k]
        cal_k = _train_scalar_fold(k, tr_items, args)
        w = cal_k.linear.weight.detach().reshape(-1).numpy()
        b = cal_k.linear.bias.detach().reshape(-1).numpy()
        learned_vecs.append(np.concatenate([w, b]))

        with torch.inference_mode():
            for it in ev_items:
                probs = torch.sigmoid(cal_k(it["base_logits"]).reshape(-1)).tolist()
                scalar_chunks[it["stem"]] = [
                    (float(ts), float(te), float(p))
                    for ts, te, p in zip(it["t_starts"], it["t_ends"], probs)
                ]

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in seq_items}

    base_res = _print_comparison_block(
        f"BACKBONE SOLO OOF ({cv_dir.name} / {model_name}) su {len(gt)} video",
        base_chunks,
        fold_of,
        gt,
        args.thresholds,
        args.folds,
        args.bootstrap,
    )
    scalar_res = _print_comparison_block(
        f"SCALAR CAUSAL HEAD (6 params) OOF ({cv_dir.name} / {model_name}) su {len(gt)} video",
        scalar_chunks,
        fold_of,
        gt,
        args.thresholds,
        args.folds,
        args.bootstrap,
    )

    mean_params = np.mean(learned_vecs, axis=0)
    names = ("w_z", "w_dz_mean", "w_dz_prev", "w_prev_max", "w_first", "bias")
    print("Pesi medi appresi (6 params): " + ", ".join(f"{n}={v:+.3f}" for n, v in zip(names, mean_params)))
    delta = scalar_res["f1_thr050"] - base_res["f1_thr050"]
    print(f">>> Scalar 6-param a thr=0.50: {base_res['f1_thr050']:.4f} -> {scalar_res['f1_thr050']:.4f} ({delta:+.4f})")

    return base_chunks, scalar_chunks, fold_of, {
        "cv_dir": str(cv_dir),
        "model_name": model_name,
        "backbone_oof": base_res,
        "scalar_head_oof": scalar_res,
        "mean_weights": {n: float(v) for n, v in zip(names, mean_params)},
    }


def run_teacher_oof_check(
    dir_a: Path,
    dir_b: Path,
    chunks_a: Chunks,
    chunks_b: Chunks,
    scalar_a: Chunks,
    scalar_b: Chunks,
    fold_of: dict[str, int],
    gt: dict[str, Any],
    n_folds: int,
    n_boot: int,
) -> dict[str, Any]:
    """Valuta il Teacher OOF a 2 modelli su tutti i 400 video (raw e calibrato scalare)."""
    print(f"\n=== TEACHER OOF (2 modelli) su {len(gt)} video: {dir_a.name} + {dir_b.name} ===")
    raw_results: dict[str, Any] = {}
    best_raw = ("", -1.0)
    for wa, wb in ((0.5, 0.5), (0.6, 0.4), (0.4, 0.6)):
        blended = _blend_chunks_multi([chunks_a, chunks_b], [wa, wb])
        tag_w = f"{int(wa*100)}/{int(wb*100)}"
        for thr in (0.45, 0.50, 0.55, 0.60):
            evals = evaluate_pooled(blended, gt, thr)
            m = _metrics(evals)
            label = f"RAW {tag_w} @{thr:.2f}"
            print(_row(label, m))
            raw_results[label] = {"f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "delay": m["delay_abs_mean"]}
            if m["f1"] > best_raw[1]:
                best_raw = (label, m["f1"])

    print("\n--- Teacher OOF con prob calibrate (Scalar 6-param OOF) @ thr=0.50 ---")
    cal_results: dict[str, Any] = {}
    for wa, wb in ((0.5, 0.5), (0.6, 0.4), (0.4, 0.6)):
        blended_cal = _blend_chunks_multi([scalar_a, scalar_b], [wa, wb])
        evals_050 = evaluate_pooled(blended_cal, gt, 0.50)
        m = _metrics(evals_050)
        lo, hi = bootstrap_f1_ci(evals_050, n_boot=n_boot)
        by_ev = ev.group_breakdown(evals_050, "event_type", t_max=10.0, m_target=2.0)
        by_tod = ev.group_breakdown(evals_050, "time_of_day", t_max=10.0, m_target=2.0)
        st_r = by_ev.get("static dumping", {}).get("recall", 0.0)
        dy_r = by_ev.get("dynamic dumping", {}).get("recall", 0.0)
        day_f1 = by_tod.get("day", {}).get("f1", 0.0)
        night_f1 = by_tod.get("night", {}).get("f1", 0.0)
        per_fold = [_metrics([e for e in evals_050 if fold_of[e.stem] == i])["f1"] for i in range(n_folds)]
        label = f"CAL {int(wa*100)}/{int(wb*100)} @0.50"
        print(
            _row(label, m)
            + f" | IC=[{lo:.3f},{hi:.3f}] | stR={st_r:.3f} dyR={dy_r:.3f} day={day_f1:.3f} night={night_f1:.3f} "
            + f"| fold={np.mean(per_fold):.3f}+-{np.std(per_fold):.3f}"
        )
        cal_results[label] = {
            "f1": m["f1"],
            "ci95": [lo, hi],
            "precision": m["precision"],
            "recall": m["recall"],
            "delay": m["delay_abs_mean"],
            "status_counts": m.get("status_counts", {}),
            "stR": st_r,
            "dyR": dy_r,
            "day": day_f1,
            "night": night_f1,
            "per_fold": per_fold,
        }

    print(f"\nMiglior Teacher RAW: {best_raw[0]} -> F1={best_raw[1]:.4f}")
    return {"raw": raw_results, "calibrated_thr050": cal_results, "best_raw": best_raw}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diagnostica OOF su cache oof_features.pt (zero accesso a val/)")
    p.add_argument("--cv-dirs", type=Path, nargs="+", required=True, help="Una o due cartelle CV con oof_features.pt")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.03)
    p.add_argument("--pos-weight", type=float, default=1.5)
    p.add_argument("--early-weight", type=float, default=2.0)
    p.add_argument("--max-loss-weight", type=float, default=0.5)
    p.add_argument("--max-videos", type=int, default=None, help="Solo per smoke test locale")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    records = load_video_records(config.TRAIN_DIR)  # SOLO train/: val/ non viene mai aperto
    if args.max_videos is not None:
        records = _limit_records_balanced(records, max_videos=args.max_videos, seed=args.seed)
    _ = make_stratified_folds(records, args.folds, args.seed)

    per_model: list[tuple[Path, Chunks, Chunks, dict[str, int], dict[str, Any]]] = []
    summaries: list[dict[str, Any]] = []
    for d in args.cv_dirs:
        base_c, scal_c, fold_of, summ = run_scalar_temporal_cv(d, records, args)
        per_model.append((d, base_c, scal_c, fold_of, summ))
        summaries.append(summ)

    report: dict[str, Any] = {"models": summaries}
    if len(per_model) >= 2:
        gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
        common_stems = set(per_model[0][1].keys()) & set(per_model[1][1].keys())
        gt = {s: gt_all[s] for s in common_stems}
        report["teacher_oof"] = run_teacher_oof_check(
            per_model[0][0],
            per_model[1][0],
            per_model[0][1],
            per_model[1][1],
            per_model[0][2],
            per_model[1][2],
            per_model[0][3],
            gt,
            args.folds,
            args.bootstrap,
        )

    out_path = args.cv_dirs[0].parent / "oof_checks_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport salvato in: {out_path}")


if __name__ == "__main__":
    main()
