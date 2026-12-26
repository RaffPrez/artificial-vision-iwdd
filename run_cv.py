"""Cross-validation stratificata k-fold SOLO su dataset/train/ (400 video).

`dataset/val/` NON viene mai letto da questo script: resta intatto per un'unica verifica finale.

Per ogni fold:
  1. si addestra con la stessa ricetta a 2 stadi di train.py sui video degli altri fold
     (il 10% di essi, stratificato, e' un validation INTERNO usato solo per early stopping /
     scelta del checkpoint: il fold escluso non viene mai usato per decidere nulla);
  2. si estraggono i punteggi chunk-per-chunk (inferenza causale identica a test.py)
     sui video del fold escluso e si salvano su disco (ripresa automatica se Colab si disconnette).

A fine corsa si valutano insieme le predizioni "out-of-fold" di tutti i 400 video con le metriche
ufficiali di eval.py: F1/P/R/Delay per soglia, F1 per fold (media +- std) e intervallo di
confidenza bootstrap al 95% (ricampionando i video).

Uso (Colab):
    python -u run_cv.py --model r2plus1d_18 --use-cache --cache-dir /content/cache_local
    python -u run_cv.py --model s3d --use-cache --cache-dir /content/cache_local --epochs-ft 20
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
import eval as ev
from eval_ensemble import _extract_model_chunks
from src.dataset import (
    IWDDClipDataset,
    VideoRecord,
    _limit_records_balanced,
    load_teacher_oof_chunks,
    load_video_records,
    split_records_stratified,
)
from src.model import (
    build_action_model,
    count_parameters,
    get_model_spec,
    get_optimizer_param_groups,
    save_checkpoint,
    set_trainable_stage,
    MODEL_REGISTRY,
    load_checkpoint,
)
from src.postprocess import OnlineDumpingPostprocessor
from train import _run_stage, build_stage_b_scheduler, set_seed

Chunks = dict[str, list[tuple[float, float, float]]]


def make_stratified_folds(
    records: Sequence[VideoRecord], k: int, seed: int
) -> list[list[VideoRecord]]:
    """Divide i VIDEO in k fold disgiunti, stratificati per (event_type, time_of_day)."""
    if k < 2:
        raise ValueError("Servono almeno 2 fold.")
    strata: dict[tuple[str, str], list[VideoRecord]] = {}
    for rec in records:
        strata.setdefault((rec.event_type, rec.time_of_day), []).append(rec)

    rng = random.Random(seed)
    folds: list[list[VideoRecord]] = [[] for _ in range(k)]
    offset = 0
    for key in sorted(strata):
        group = list(strata[key])
        rng.shuffle(group)
        for i, rec in enumerate(group):
            folds[(offset + i) % k].append(rec)
        offset = (offset + len(group)) % k  # bilancia la dimensione dei fold tra gli strati
    for fold in folds:
        fold.sort(key=lambda r: r.stem)
    return folds


def _fold_paths(out_dir: Path, fold_idx: int) -> tuple[Path, Path]:
    return out_dir / f"fold{fold_idx}.pt", out_dir / f"oof_fold{fold_idx}.json"


def train_one_fold(
    args: argparse.Namespace,
    fold_idx: int,
    train_recs: list[VideoRecord],
    ckpt_path: Path,
    device: torch.device,
    teacher_chunks: Chunks | None = None,
) -> None:
    """Fine-tuning a 2 stadi (stessa ricetta di train.py) su un fold."""
    set_seed(args.seed + fold_idx)
    spec = get_model_spec(args.model)
    img_size = args.img_size or spec.img_size
    use_amp = device.type == "cuda"

    if args.no_inner_val:
        inner_train = train_recs
        inner_val: list[VideoRecord] = []
    else:
        inner_train, inner_val = split_records_stratified(
            train_recs, holdout_frac=0.10, seed=args.seed + fold_idx
        )
        if not inner_val:
            raise RuntimeError("Validation interno vuoto: aumenta --max-videos o riduci --folds.")

    def _ds(recs: list[VideoRecord], is_train: bool) -> IWDDClipDataset:
        return IWDDClipDataset(
            records=recs,
            img_size=img_size,
            target_fps=args.target_fps,
            mean=spec.mean,
            std=spec.std,
            is_train=is_train,
            use_cache=args.use_cache,
            cache_dir=args.cache_dir,
            seed=args.seed + fold_idx,
            pos_per_video=args.pos_per_video if is_train else 1,
            teacher_chunks=teacher_chunks if is_train else None,
            kd_alpha=args.kd_alpha if is_train else 0.0,
            balanced_night_aug=args.balanced_night_aug if is_train else False,
            num_classes=args.num_classes,
            motion_crop_prob=args.motion_crop_prob if is_train else 0.0,
            boundary_hard_neg=args.boundary_hard_neg if is_train else False,
        )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        _ds(inner_train, True), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin,
    )
    if args.no_inner_val:
        val_loader = None
        print(
            f"  [fold {fold_idx}] train={len(inner_train)} video | no inner val "
            f"(full fold, EMA={args.ema_decay}, MixUp={args.mixup_alpha}, pos/vid={args.pos_per_video})"
        )
    else:
        val_loader = DataLoader(
            _ds(inner_val, False), batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin,
        )
        print(
            f"  [fold {fold_idx}] train={len(inner_train)} video | val interno={len(inner_val)} video"
        )

    model = build_action_model(
        name=args.model,
        pretrained=not args.no_pretrained,
        num_classes=args.num_classes,
        dropout=args.dropout,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    cfg_snapshot: dict[str, Any] = {
        "clip_len": config.CLIP_LEN,
        "target_fps": float(args.target_fps),
        "img_size": img_size,
        "mean": list(spec.mean),
        "std": list(spec.std),
        "threshold": config.THRESHOLD,
        "stride_sec": float(config.CLIP_LEN / float(args.target_fps)),
        "onset_rule": config.ONSET_RULE,
    }

    def _save_best(metrics: dict[str, float]) -> None:
        save_checkpoint(
            ckpt_path, model, model_name=args.model, num_classes=args.num_classes, dropout=args.dropout,
            config_dict=cfg_snapshot, extra={"cv_fold": fold_idx, "inner_val_metrics": metrics},
        )

    if args.epochs_head > 0:
        set_trainable_stage(model, args.model, "head")
        t, tot = count_parameters(model)
        print(f"  [fold {fold_idx}] Stadio A | params addestrabili {t:,}/{tot:,}")
        opt = torch.optim.AdamW(
            get_optimizer_param_groups(model, args.model, 0.0, args.head_lr, args.weight_decay)
        )
        _run_stage(
            f"F{fold_idx}-A", model, train_loader, val_loader, criterion, opt, None,
            epochs=args.epochs_head, device=device, use_amp=use_amp, patience=0,
            label_smoothing=args.label_smoothing,
            on_best=(_save_best if (val_loader is not None or args.epochs_ft <= 0) else None),
            grad_accum=args.grad_accum,
        )

    if args.epochs_ft > 0:
        set_trainable_stage(
            model, args.model, "partial", unfreeze_blocks=args.unfreeze_blocks
        )
        t, tot = count_parameters(model)
        print(
            f"  [fold {fold_idx}] Stadio B (LLRD={args.llrd}, warmup={args.warmup_epochs}) "
            f"| params addestrabili {t:,}/{tot:,}"
        )
        opt = torch.optim.AdamW(
            get_optimizer_param_groups(
                model,
                args.model,
                args.backbone_lr,
                args.ft_head_lr,
                args.weight_decay,
                layer_decay=args.llrd,
            )
        )
        sched = build_stage_b_scheduler(
            opt, args.epochs_ft, warmup_epochs=args.warmup_epochs
        )
        _run_stage(
            f"F{fold_idx}-B", model, train_loader, val_loader, criterion, opt, sched,
            epochs=args.epochs_ft, device=device, use_amp=use_amp, patience=args.patience,
            label_smoothing=args.label_smoothing, on_best=_save_best,
            mixup_alpha=args.mixup_alpha, ema_decay=args.ema_decay,
            grad_accum=args.grad_accum,
        )


def score_fold(
    ckpt_path: Path, held_out: list[VideoRecord], device: torch.device
) -> Chunks:
    """Punteggi chunk-per-chunk (inferenza causale come test.py) sui video del fold escluso."""
    model, meta = load_checkpoint(ckpt_path, device=device)
    model.eval()
    return _extract_model_chunks([r.video_path for r in held_out], model, meta, device)


def _onset_from_chunks(chunks: list[tuple[float, float, float]], thr: float) -> int | None:
    pp = OnlineDumpingPostprocessor(
        threshold=thr, persistence_k=1, smooth_prev=False, onset_rule=config.ONSET_RULE
    )
    for t0, t1, p in chunks:
        pp.update(p, t_start=t0, t_end=t1)
    return pp.onset


def evaluate_pooled(chunks: Chunks, gt: dict[str, Any], thr: float) -> list[Any]:
    """Valuta con le funzioni ufficiali di eval.py e restituisce la lista VideoEval."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for stem, ch in chunks.items():
            onset = _onset_from_chunks(ch, thr)
            with (tmp_dir / f"{stem}.txt").open("w", encoding="utf-8") as f:
                if onset is not None:
                    f.write(str(onset))
        return [
            ev.evaluate_video(stem, gt[stem], str(tmp_dir), delta_t=5.0, t_max=10.0)
            for stem in chunks
        ]


def _metrics(evals: list[Any]) -> dict[str, Any]:
    return ev.compute_metrics(evals, t_max=10.0, m_target=2.0, gpu_gib=None)


def bootstrap_f1_ci(
    evals: list[Any], n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """Intervallo di confidenza 95% dell'F1 ricampionando i video con reinserimento."""
    rng = np.random.default_rng(seed)
    n = len(evals)
    f1s = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        f1s.append(_metrics([evals[i] for i in idx])["f1"])
    lo, hi = np.percentile(f1s, [2.5, 97.5])
    return float(lo), float(hi)


def _row(name: str, m: dict[str, Any]) -> str:
    sc = m.get("status_counts", {})
    d = f"{m['delay_abs_mean']:.3f}s" if m["delay_abs_mean"] is not None else "N/A"
    return (
        f"{name:<14} | F1={m['f1']:.4f} | P={m['precision']:.3f} R={m['recall']:.3f} | D={d:<7} | "
        f"e={sc.get('mislocalized_early', 0)} fa={sc.get('false_alarm', 0)} m={sc.get('missed', 0)}"
    )


def _print_fold_summary(fold_idx: int, chunks: Chunks, thresholds: Sequence[float]) -> None:
    """Stampa subito il riepilogo del singolo fold usando SOLO le label di dataset/train/."""
    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in chunks}
    summary_thrs = sorted({float(t) for t in (0.45, 0.50, 0.55, 0.60)} & {float(t) for t in thresholds})
    if not summary_thrs:
        summary_thrs = [0.50]
    print(f"  [fold {fold_idx}] Riepilogo su {len(chunks)} video esclusi (train/):")
    for thr in summary_thrs:
        evals = evaluate_pooled(chunks, gt, thr)
        m = _metrics(evals)
        print("    " + _row(f"F{fold_idx} thr={thr:.2f}", m))


def aggregate(
    out_dir: Path, fold_files: list[Path], thresholds: Sequence[float], n_boot: int
) -> dict[str, Any]:
    pooled: Chunks = {}
    fold_of: dict[str, int] = {}
    for i, fp in enumerate(fold_files):
        data = json.loads(fp.read_text(encoding="utf-8"))
        for stem, ch in data.items():
            pooled[stem] = [tuple(c) for c in ch]  # type: ignore[misc]
            fold_of[stem] = i

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in pooled}
    print(f"\n=== CROSS-VALIDATION ({len(fold_files)} fold) su {len(pooled)} video di train/ ===")

    report: dict[str, Any] = {"n_videos": len(pooled), "thresholds": {}}
    best_thr, best_f1 = 0.5, -1.0
    for thr in thresholds:
        evals = evaluate_pooled(pooled, gt, thr)
        m = _metrics(evals)
        print(_row(f"OOF thr={thr:.2f}", m))
        report["thresholds"][f"{thr:.2f}"] = {
            k: m[k] for k in ("f1", "precision", "recall", "delay_abs_mean")
        } | {"status_counts": m.get("status_counts", {})}
        if m["f1"] > best_f1:
            best_f1, best_thr = m["f1"], thr

    evals_050 = evaluate_pooled(pooled, gt, 0.50)
    lo, hi = bootstrap_f1_ci(evals_050, n_boot=n_boot)
    m050 = _metrics(evals_050)
    print(f"\nF1 pooled a thr=0.50: {m050['f1']:.4f}  (IC 95% bootstrap: [{lo:.4f}, {hi:.4f}])")
    by_ev = ev.group_breakdown(evals_050, "event_type", t_max=10.0, m_target=2.0)
    by_tod = ev.group_breakdown(evals_050, "time_of_day", t_max=10.0, m_target=2.0)
    st_r = by_ev.get("static dumping", {}).get("recall", 0.0)
    dy_r = by_ev.get("dynamic dumping", {}).get("recall", 0.0)
    day_f1 = by_tod.get("day", {}).get("f1", 0.0)
    night_f1 = by_tod.get("night", {}).get("f1", 0.0)
    print(f"Breakdown thr=0.50: stR={st_r:.3f} dyR={dy_r:.3f} | day={day_f1:.3f} night={night_f1:.3f}")
    report["f1_thr050_ci95"] = [lo, hi]
    report["breakdown_thr050"] = {
        "static_recall": st_r,
        "dynamic_recall": dy_r,
        "day_f1": day_f1,
        "night_f1": night_f1,
    }

    per_fold = []
    for i in range(len(fold_files)):
        sub = [e for e in evals_050 if fold_of[e.stem] == i]
        per_fold.append(_metrics(sub)["f1"])
    print(
        "F1 per fold a thr=0.50: "
        + ", ".join(f"{x:.3f}" for x in per_fold)
        + f"  -> media {np.mean(per_fold):.4f} +- {np.std(per_fold):.4f}"
    )
    print(f"Soglia con F1 pooled massimo: {best_thr:.2f} (F1={best_f1:.4f}) — solo indicativa, scelta sugli stessi dati.")
    report["f1_per_fold_thr050"] = per_fold
    report["best_thr_pooled"] = best_thr
    (out_dir / "cv_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report salvato in: {out_dir / 'cv_report.json'}")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-validation k-fold su dataset/train/ (mai su val/)")
    p.add_argument("--model", default="r2plus1d_18", choices=sorted(MODEL_REGISTRY))
    p.add_argument("--tag", default=None, help="Nome esperimento (default: nome modello)")
    p.add_argument("--out-dir", type=Path, default=Path("results_cv"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--run-folds", type=int, nargs="+", default=None, help="Esegui solo questi fold (es. 0 1)")
    p.add_argument("--aggregate-only", action="store_true", help="Non addestra: aggrega i fold gia' calcolati")
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--target-fps", type=float, default=float(config.TARGET_FPS), help="FPS campionamento clip (5.0 -> 3.2s, 3.0 -> 5.33s)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument("--epochs-head", type=int, default=4)
    p.add_argument("--epochs-ft", type=int, default=15)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr", type=float, default=3e-5)
    p.add_argument("--ft-head-lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--unfreeze-blocks", type=int, default=None)
    p.add_argument("--llrd", type=float, default=1.0)
    p.add_argument("--warmup-epochs", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--num-classes", type=int, default=1, choices=[1, 3], help="1=binario, 3=normal/static/dynamic")
    p.add_argument("--motion-crop-prob", type=float, default=0.0, help="Probabilita' motion-crop 55%% in train (es. 0.25)")
    p.add_argument("--boundary-hard-neg", action="store_true", help="Concentra hard negatives nella fascia di avvicinamento pre-g")
    p.add_argument("--teacher-tta-zoom", action="store_true", help="Carica soft target KD da tta_zoom_fold*.json se presenti")
    p.add_argument("--teacher-zoom-weight", type=float, default=0.25, help="Peso zoom usato per i soft target KD del teacher")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--pos-per-video", type=int, default=1)
    p.add_argument("--mixup-alpha", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--no-inner-val", action="store_true", help="Addestra su tutto il fold con cosine + EMA senza val interno")
    p.add_argument("--teacher-dirs", type=Path, nargs="+", default=None, help="Cartelle CV del teacher OOF per Knowledge Distillation")
    p.add_argument("--teacher-weights", type=float, nargs="+", default=None, help="Pesi del teacher (default uguali)")
    p.add_argument("--kd-alpha", type=float, default=0.0, help="Peso soft-target del teacher in [0, 1] (es. 0.4)")
    p.add_argument("--kd-temp", type=float, default=1.0, help="Temperatura sui logit del teacher (es. 1.5)")
    p.add_argument("--balanced-night-aug", action="store_true", help="Applica low-light/IR aug al 25%% sia su positivi che negativi diurni")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--use-cache", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--max-videos", type=int, default=None, help="Solo per smoke test")
    p.add_argument("--no-pretrained", action="store_true", help="Solo per smoke test offline")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag or args.model
    out_dir = args.out_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_video_records(config.TRAIN_DIR)  # SOLO train/: val/ non viene mai aperto
    if args.max_videos is not None:
        records = _limit_records_balanced(records, max_videos=args.max_videos, seed=args.seed)
    folds = make_stratified_folds(records, args.folds, args.seed)
    print(
        f"Device: {device} | Modello: {args.model} | {len(records)} video di train/ "
        f"in {args.folds} fold: {[len(f) for f in folds]} | output: {out_dir}"
    )

    teacher_chunks: Chunks | None = None
    if args.teacher_dirs and args.kd_alpha > 0.0:
        teacher_chunks = load_teacher_oof_chunks(
            args.teacher_dirs,
            args.teacher_weights,
            kd_temp=args.kd_temp,
            use_tta_zoom=args.teacher_tta_zoom,
            zoom_weight=args.teacher_zoom_weight,
        )
        print(
            f"[KD] Caricati soft target OOF per {len(teacher_chunks)} video da "
            f"{[str(d) for d in args.teacher_dirs]} (alpha={args.kd_alpha}, T={args.kd_temp}, "
            f"tta_zoom={args.teacher_tta_zoom}, zw={args.teacher_zoom_weight})"
        )

    fold_ids = args.run_folds if args.run_folds is not None else list(range(args.folds))
    if not args.aggregate_only:
        for k in fold_ids:
            ckpt, scores = _fold_paths(out_dir, k)
            if scores.is_file():
                print(f"[fold {k}] punteggi gia' presenti, salto ({scores.name}).")
                continue
            t0 = time.perf_counter()
            held_out = folds[k]
            train_recs = [r for i, f in enumerate(folds) if i != k for r in f]
            print(f"\n=== FOLD {k}/{args.folds - 1}: train {len(train_recs)} | escluso {len(held_out)} ===")
            if not ckpt.is_file():
                train_one_fold(args, k, train_recs, ckpt, device, teacher_chunks=teacher_chunks)
            chunks = score_fold(ckpt, held_out, device)
            scores.write_text(json.dumps(chunks), encoding="utf-8")
            _print_fold_summary(k, chunks, args.thresholds)
            print(f"[fold {k}] completato in {(time.perf_counter() - t0) / 60:.1f} min")

    fold_files = [_fold_paths(out_dir, k)[1] for k in range(args.folds)]
    present = [fp for fp in fold_files if fp.is_file()]
    if len(present) < args.folds:
        print(f"\nFold completati: {len(present)}/{args.folds}. Rilancia per completare e aggregare.")
        return
    aggregate(out_dir, present, args.thresholds, args.bootstrap)


if __name__ == "__main__":
    main()
