"""Passo 3: Estrazione feature OOF e 5-fold CV di CausalTemporalHead SOLO su dataset/train/.

`dataset/val/` NON viene mai letto da questo script: resta intatto per un'unica verifica finale.

Sfrutta i 5 checkpoint gia' addestrati in una cartella CV (es. results_cv/s3d_v3_ema/fold0..4.pt):
  1. Estrae in streaming causale le feature f_t e i logit base z_t per tutti i 400 video
     (ciascun video viene processato col checkpoint del fold che NON lo ha visto in training)
     e li salva in <cv-dir>/oof_features.pt;
  2. Addestra e valuta in 5-fold CV la piccola testa temporale causale (GRU + delta dai chunk
     precedenti) sull'intera timeline reale di ogni video;
  3. Confronta Backbone solo (OOF) vs Backbone + CausalTemporalHead (OOF) sui 400 video.

Uso (Colab):
    python -u run_temporal_cv.py --cv-dir results_cv/s3d_v3_ema
    python -u run_temporal_cv.py --cv-dir results_cv/r2plus1d_v3_ema
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
import eval as ev
from run_cv import _metrics, _row, bootstrap_f1_ci, evaluate_pooled, make_stratified_folds
from src.dataset import VideoRecord, _limit_records_balanced, load_video_records
from src.model import extract_features_and_logit, get_feature_dim, load_checkpoint
from src.temporal_head import CausalTemporalHead
from test import _clip_to_tensor
from train import ModelEMA, set_seed


def _extract_video_features_streaming(
    video_path: Path,
    model: torch.nn.Module,
    model_name: str,
    meta: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Estrae (feats, base_logits, t_starts, t_ends) con la stessa logica streaming di test.py."""
    cfg = meta.get("config", {})
    clip_len = int(cfg.get("clip_len", config.CLIP_LEN))
    target_fps = float(cfg.get("target_fps", config.TARGET_FPS))
    img_size = int(cfg.get("img_size", meta.get("img_size", config.IMG_SIZE)))
    stride_sec = float(cfg.get("stride_sec", config.STRIDE_SEC))
    stride_steps = max(1, int(round(stride_sec * target_fps)))

    mean = meta.get("mean", cfg.get("mean", config.MEAN))
    std = meta.get("std", cfg.get("std", config.STD))
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = 30.0

    frame_buffer: deque[np.ndarray] = deque(maxlen=clip_len)
    time_buffer: deque[float] = deque(maxlen=clip_len)
    feats_list: list[torch.Tensor] = []
    logits_list: list[torch.Tensor] = []
    t_starts: list[float] = []
    t_ends: list[float] = []

    next_sample_t = 0.0
    samples_since_eval = 0
    last_timestamp = 0.0
    frame_idx = 0
    use_amp = device.type == "cuda"

    def _run_chunk(frames_rgb: list[np.ndarray], ts: float, te: float) -> None:
        x = _clip_to_tensor(frames_rgb, mean_t, std_t, device)
        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            feat, logit = extract_features_and_logit(model, model_name, x)
        feats_list.append(feat[0].detach().cpu().to(torch.float16))
        logits_list.append(logit[0].detach().cpu().to(torch.float32).reshape(1))
        t_starts.append(float(ts))
        t_ends.append(float(te))

    try:
        while True:
            if not cap.grab():
                break
            frame_bgr = None
            timestamp_sec = frame_idx / fps
            last_timestamp = timestamp_sec
            frame_idx += 1

            while timestamp_sec + 1e-6 >= next_sample_t:
                if frame_bgr is None:
                    ok, frame_bgr = cap.retrieve()
                    if not ok or frame_bgr is None:
                        break
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                rgb_resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
                frame_buffer.append(rgb_resized)
                time_buffer.append(timestamp_sec)
                samples_since_eval += 1
                next_sample_t += 1.0 / target_fps

                if len(frame_buffer) == clip_len and samples_since_eval >= stride_steps:
                    t_start = time_buffer[0]
                    t_end = max(t_start + clip_len / target_fps, timestamp_sec)
                    _run_chunk(list(frame_buffer), t_start, t_end)
                    samples_since_eval = 0
    finally:
        cap.release()

    if len(frame_buffer) > 0 and (len(t_ends) == 0 or samples_since_eval >= max(1, clip_len // 3)):
        padded = list(frame_buffer)
        while len(padded) < clip_len:
            padded.append(padded[-1])
        _run_chunk(padded, time_buffer[0], last_timestamp)

    return {
        "feats": torch.stack(feats_list, dim=0),        # (T, D) float16
        "base_logits": torch.stack(logits_list, dim=0), # (T, 1) float32
        "t_starts": t_starts,
        "t_ends": t_ends,
    }


def extract_oof_features(
    cv_dir: Path,
    records: Sequence[VideoRecord],
    folds: list[list[VideoRecord]],
    device: torch.device,
    reextract: bool = False,
) -> dict[str, dict[str, Any]]:
    """Estrae e mette in cache le feature OOF di tutti i 400 video dai 5 checkpoint fold0..4.pt."""
    cache_path = cv_dir / "oof_features.pt"
    if cache_path.is_file() and not reextract:
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"[Feature OOF] Riuso cache esistente: {cache_path} ({len(data)} video)")
        return data

    out: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    for k, fold_recs in enumerate(folds):
        ckpt_path = cv_dir / f"fold{k}.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint fold mancante: {ckpt_path}")

        oof_json = cv_dir / f"oof_fold{k}.json"
        if oof_json.is_file():
            saved_stems = set(json.loads(oof_json.read_text(encoding="utf-8")).keys())
            expected_stems = {r.stem for r in fold_recs}
            if saved_stems != expected_stems:
                raise RuntimeError(
                    f"Mismatch fold {k}: oof_fold{k}.json ha {len(saved_stems)} video, "
                    f"ma make_stratified_folds ne attendeva {len(expected_stems)}."
                )

        model, meta = load_checkpoint(ckpt_path, device=device)
        model_name = str(meta["model_name"])
        feat_dim = get_feature_dim(model, model_name)
        print(f"  [OOF fold {k}] carico {ckpt_path.name} ({model_name}, D={feat_dim}) su {len(fold_recs)} video...")

        for idx, rec in enumerate(fold_recs, 1):
            item = _extract_video_features_streaming(rec.video_path, model, model_name, meta, device)
            item["fold"] = k
            item["model_name"] = model_name
            item["feat_dim"] = feat_dim
            out[rec.stem] = item
            if idx % 40 == 0 or idx == len(fold_recs):
                print(f"    estratti {idx}/{len(fold_recs)} video...")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tmp = cache_path.with_suffix(".tmp.pt")
    torch.save(out, tmp)
    tmp.replace(cache_path)
    print(f"[Feature OOF] Salvati {len(out)} video in {cache_path} ({time.perf_counter() - t0:.1f}s)")
    return out


def build_video_targets(
    rec: VideoRecord,
    t_starts: Sequence[float],
    t_ends: Sequence[float],
    pos_weight: float = 1.5,
    early_weight: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Costruisce (targets, weights, early_mask) sulla timeline reale dei chunk di un video."""
    n_chunks = len(t_ends)
    if not rec.is_positive:
        return (
            torch.zeros(n_chunks, dtype=torch.float32),
            torch.ones(n_chunks, dtype=torch.float32),
            torch.zeros(n_chunks, dtype=torch.bool),
        )

    g = float(rec.onset)
    targets = torch.zeros(n_chunks, dtype=torch.float32)
    weights = torch.zeros(n_chunks, dtype=torch.float32)
    early_mask = torch.zeros(n_chunks, dtype=torch.bool)

    has_pos = False
    for idx, te in enumerate(t_ends):
        p_t = float(math.floor(te))
        if p_t < g - 5.0:
            early_mask[idx] = True
            targets[idx] = 0.0
            weights[idx] = float(early_weight)
        elif g <= te <= g + 6.5 and (g - 5.0 <= p_t <= g + 10.0):
            targets[idx] = 1.0
            weights[idx] = float(pos_weight)
            has_pos = True

    if not has_pos and n_chunks > 0:
        valid_idxs = [
            i for i, te in enumerate(t_ends)
            if (g - 5.0 <= math.floor(te) <= g + 10.0)
        ]
        pool = valid_idxs if valid_idxs else [n_chunks - 1]
        best_idx = min(pool, key=lambda i: abs(t_ends[i] - (g + 1.6)))
        targets[best_idx] = 1.0
        weights[best_idx] = float(pos_weight)
        early_mask[best_idx] = False

    return targets, weights, early_mask


def compute_temporal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    early_mask: torch.Tensor,
    is_positive: bool,
    label_smoothing: float = 0.03,
    max_loss_weight: float = 0.5,
) -> torch.Tensor:
    """Loss per singolo video: BCE pesata sui chunk + soppressione max-logit anti-FA/early."""
    z = logits.reshape(-1)
    if label_smoothing > 0.0:
        smooth_targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    else:
        smooth_targets = targets

    mask = weights > 0
    if mask.any():
        bce = F.binary_cross_entropy_with_logits(z[mask], smooth_targets[mask], reduction="none")
        chunk_loss = (bce * weights[mask]).sum() / weights[mask].sum()
    else:
        chunk_loss = z.sum() * 0.0

    neg_smooth = torch.tensor(0.5 * label_smoothing, device=z.device, dtype=z.dtype)
    if not is_positive:
        aux_loss = F.binary_cross_entropy_with_logits(z.max(), neg_smooth)
    elif early_mask.any():
        aux_loss = F.binary_cross_entropy_with_logits(z[early_mask].max(), neg_smooth)
    else:
        aux_loss = z.sum() * 0.0

    return chunk_loss + float(max_loss_weight) * aux_loss


def _train_temporal_fold(
    fold_idx: int,
    train_items: list[dict[str, Any]],
    feat_dim: int,
    args: argparse.Namespace,
    device: torch.device,
) -> CausalTemporalHead:
    set_seed(args.seed + 100 + fold_idx)
    rng = random.Random(args.seed + 100 + fold_idx)

    head = CausalTemporalHead(
        feat_dim=feat_dim,
        proj_dim=args.proj_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    ema = ModelEMA(head, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    for _epoch in range(1, args.epochs + 1):
        head.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)

        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            losses: list[torch.Tensor] = []

            for i in batch_idx:
                it = train_items[i]
                feats = it["feats"].to(device=device, dtype=torch.float32).unsqueeze(0)
                base_logits = it["base_logits"].to(device=device, dtype=torch.float32).unsqueeze(0)
                if args.noise_std > 0.0:
                    feats = feats + torch.randn_like(feats) * float(args.noise_std)

                pred_logits = head(feats, base_logits)
                loss_v = compute_temporal_loss(
                    pred_logits,
                    it["targets"].to(device),
                    it["weights"].to(device),
                    it["early_mask"].to(device),
                    is_positive=bool(it["is_positive"]),
                    label_smoothing=args.label_smoothing,
                    max_loss_weight=args.max_loss_weight,
                )
                losses.append(loss_v)

            batch_loss = torch.stack(losses).mean()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
            optimizer.step()
            if ema is not None:
                ema.update(head)

        scheduler.step()

    out_head = ema.module if ema is not None else head
    out_head.eval()
    return out_head


def _print_comparison_block(
    title: str,
    chunks: dict[str, list[tuple[float, float, float]]],
    fold_of: dict[str, int],
    gt: dict[str, Any],
    thresholds: Sequence[float],
    n_folds: int,
    n_boot: int,
) -> dict[str, Any]:
    print(f"\n=== {title} ===")
    res: dict[str, Any] = {"thresholds": {}}
    best_thr, best_f1 = 0.5, -1.0
    for thr in thresholds:
        evals = evaluate_pooled(chunks, gt, thr)
        m = _metrics(evals)
        print(_row(f"OOF thr={thr:.2f}", m))
        res["thresholds"][f"{thr:.2f}"] = {
            k: m[k] for k in ("f1", "precision", "recall", "delay_abs_mean")
        } | {"status_counts": m.get("status_counts", {})}
        if m["f1"] > best_f1:
            best_f1, best_thr = m["f1"], thr

    evals_050 = evaluate_pooled(chunks, gt, 0.50)
    lo, hi = bootstrap_f1_ci(evals_050, n_boot=n_boot)
    m050 = _metrics(evals_050)
    by_ev = ev.group_breakdown(evals_050, "event_type", t_max=10.0, m_target=2.0)
    by_tod = ev.group_breakdown(evals_050, "time_of_day", t_max=10.0, m_target=2.0)
    st_r = by_ev.get("static dumping", {}).get("recall", 0.0)
    dy_r = by_ev.get("dynamic dumping", {}).get("recall", 0.0)
    day_f1 = by_tod.get("day", {}).get("f1", 0.0)
    night_f1 = by_tod.get("night", {}).get("f1", 0.0)

    per_fold = [
        _metrics([e for e in evals_050 if fold_of[e.stem] == i])["f1"]
        for i in range(n_folds)
    ]
    print(f"F1 pooled a thr=0.50: {m050['f1']:.4f}  (IC 95% bootstrap: [{lo:.4f}, {hi:.4f}])")
    print(f"Breakdown thr=0.50: stR={st_r:.3f} dyR={dy_r:.3f} | day={day_f1:.3f} night={night_f1:.3f}")
    print(
        "F1 per fold a thr=0.50: "
        + ", ".join(f"{x:.3f}" for x in per_fold)
        + f"  -> media {np.mean(per_fold):.4f} +- {np.std(per_fold):.4f}"
    )
    res["f1_thr050"] = m050["f1"]
    res["f1_thr050_ci95"] = [lo, hi]
    res["f1_per_fold_thr050"] = per_fold
    res["best_thr_pooled"] = best_thr
    res["best_f1_pooled"] = best_f1
    res["breakdown_thr050"] = {
        "static_recall": st_r,
        "dynamic_recall": dy_r,
        "day_f1": day_f1,
        "night_f1": night_f1,
    }
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-fold CV di CausalTemporalHead SOLO su dataset/train/ (zero accesso a val/)")
    p.add_argument("--cv-dir", type=Path, required=True, help="Cartella CV con fold0..4.pt (es. results_cv/s3d_v3_ema)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--reextract", action="store_true", help="Forza ri-estrazione delle feature OOF")
    p.add_argument("--proj-dim", type=int, default=48)
    p.add_argument("--hidden-dim", type=int, default=48)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.95)
    p.add_argument("--noise-std", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.03)
    p.add_argument("--pos-weight", type=float, default=1.5)
    p.add_argument("--early-weight", type=float, default=2.0)
    p.add_argument("--max-loss-weight", type=float, default=0.5)
    p.add_argument("--max-videos", type=int, default=None, help="Solo per smoke test locale")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = load_video_records(config.TRAIN_DIR)  # SOLO train/: val/ non viene mai aperto
    if args.max_videos is not None:
        records = _limit_records_balanced(records, max_videos=args.max_videos, seed=args.seed)
    folds = make_stratified_folds(records, args.folds, args.seed)
    rec_by_stem = {r.stem: r for r in records}

    feat_map = extract_oof_features(args.cv_dir, records, folds, device, reextract=args.reextract)
    sample_item = next(iter(feat_map.values()))
    feat_dim = int(sample_item["feats"].shape[1])
    model_name = str(sample_item.get("model_name", args.cv_dir.name))

    # Costruisci gli item sequenziali con target/mask per tutti i video
    seq_items: dict[str, dict[str, Any]] = {}
    fold_of: dict[str, int] = {}
    base_chunks: dict[str, list[tuple[float, float, float]]] = {}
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
        seq_items[stem] = {
            "stem": stem,
            "fold": fold_k,
            "is_positive": rec.is_positive,
            "feats": item["feats"],
            "base_logits": item["base_logits"],
            "t_starts": t_starts,
            "t_ends": t_ends,
            "targets": targets,
            "weights": weights,
            "early_mask": early_mask,
        }
        base_probs = torch.sigmoid(item["base_logits"].reshape(-1)).tolist()
        base_chunks[stem] = [
            (float(ts), float(te), float(p)) for ts, te, p in zip(t_starts, t_ends, base_probs)
        ]

    print(
        f"\n[Temporal CV] {model_name} (D={feat_dim}) | {len(seq_items)} video di train/ | "
        f"proj={args.proj_dim}, hidden={args.hidden_dim}, epochs={args.epochs}, device={device}"
    )

    temporal_chunks: dict[str, list[tuple[float, float, float]]] = {}
    temporal_cfg = {
        "feat_dim": feat_dim,
        "proj_dim": args.proj_dim,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
    }

    for k in range(args.folds):
        tr_items = [it for it in seq_items.values() if it["fold"] != k]
        ev_items = [it for it in seq_items.values() if it["fold"] == k]
        head_k = _train_temporal_fold(k, tr_items, feat_dim, args, device)

        ckpt_t = args.cv_dir / f"temporal_fold{k}.pt"
        torch.save(
            {
                "model_name": model_name,
                "temporal_head_cfg": temporal_cfg,
                "state_dict": head_k.state_dict(),
                "fold": k,
            },
            ckpt_t,
        )

        with torch.inference_mode():
            for it in ev_items:
                feats = it["feats"].to(device=device, dtype=torch.float32).unsqueeze(0)
                base_logits = it["base_logits"].to(device=device, dtype=torch.float32).unsqueeze(0)
                logits_out = head_k(feats, base_logits).reshape(-1)
                probs = torch.sigmoid(logits_out).cpu().tolist()
                temporal_chunks[it["stem"]] = [
                    (float(ts), float(te), float(p))
                    for ts, te, p in zip(it["t_starts"], it["t_ends"], probs)
                ]
        n_params = sum(p.numel() for p in head_k.parameters())
        print(f"  [Temporal fold {k}] addestrati {len(tr_items)} -> valutati {len(ev_items)} video ({n_params:,} params)")

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in seq_items}

    base_res = _print_comparison_block(
        f"BACKBONE SOLO OOF ({model_name}) su {len(gt)} video",
        base_chunks,
        fold_of,
        gt,
        args.thresholds,
        args.folds,
        args.bootstrap,
    )
    temp_res = _print_comparison_block(
        f"BACKBONE + CAUSAL TEMPORAL HEAD OOF ({model_name}) su {len(gt)} video",
        temporal_chunks,
        fold_of,
        gt,
        args.thresholds,
        args.folds,
        args.bootstrap,
    )

    delta_050 = temp_res["f1_thr050"] - base_res["f1_thr050"]
    print(
        f"\n>>> Confronto a thr=0.50: {base_res['f1_thr050']:.4f} -> {temp_res['f1_thr050']:.4f} "
        f"({delta_050:+.4f})"
    )

    report = {
        "cv_dir": str(args.cv_dir),
        "model_name": model_name,
        "temporal_cfg": temporal_cfg,
        "backbone_oof": base_res,
        "temporal_head_oof": temp_res,
        "delta_f1_thr050": delta_050,
    }
    report_path = args.cv_dir / "temporal_cv_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report salvato in: {report_path}")


if __name__ == "__main__":
    main()
