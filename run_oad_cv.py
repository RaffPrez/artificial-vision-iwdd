"""Esperimento 1 (nuova architettura): Online Action Detection causale (LSTR-lite) + MIL Ranking Loss.

Estrae una sola volta le feature OOF (zero leakage, solo `dataset/train/`, `val/` intoccato) da:
  - `V-JEPA 2 ViT-L SSv2 v4` (`1024-d`, probabilita' base `TTA+Zoom(0.25)`)
  - `VideoMAE-Base SSv2 v4` (`768-d`, probabilita' base `Full`)
e valuta in 5-fold CV rigorosamente OOF:
  1. Baseline E19 (50/50)
  2. LSTR-OAD (solo BCE chunk-level)
  3. LSTR-OAD + MIL Ranking (d_model=48)
  4. LSTR-OAD + MIL Ranking (d_model=32, strong reg)

Uso (Colab):
    python -u run_oad_cv.py --fp16
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import math
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np
import torch

import config
import eval as ev
from run_cv import _metrics, evaluate_pooled, make_stratified_folds
from src.dataset import load_video_records
from src.model import extract_features_and_logit, load_checkpoint
from src.oad_head import CausalLSTRHead, compute_oad_mil_loss, save_oad_checkpoint
from src.tta_zoom import combine_tta_zoom_prob

Chunks = dict[str, list[tuple[float, float, float]]]

OAD_VARIANTS: dict[str, dict[str, Any]] = {
    "LSTR-BCE": {
        "d_model": 48, "n_heads": 2, "short_window": 3, "dropout": 0.4, "max_delta": 2.0,
        "wd": 2e-2, "w_bce": 1.0, "w_fa": 0.0, "w_early": 0.0, "w_pos_top1": 0.0, "w_rank": 0.0,
        "rank_margin": 1.0, "label_smoothing": 0.03,
    },
    "LSTR-MIL-d48": {
        "d_model": 48, "n_heads": 2, "short_window": 3, "dropout": 0.4, "max_delta": 2.0,
        "wd": 2e-2, "w_bce": 1.0, "w_fa": 0.5, "w_early": 0.5, "w_pos_top1": 0.5, "w_rank": 0.3,
        "rank_margin": 1.0, "label_smoothing": 0.03,
    },
    "LSTR-MIL-d32": {
        "d_model": 32, "n_heads": 2, "short_window": 3, "dropout": 0.5, "max_delta": 2.0,
        "wd": 5e-2, "w_bce": 1.0, "w_fa": 0.5, "w_early": 0.5, "w_pos_top1": 0.5, "w_rank": 0.3,
        "rank_margin": 1.0, "label_smoothing": 0.03,
    },
    "LSTR-MIL-prec": {
        "d_model": 32, "n_heads": 2, "short_window": 3, "dropout": 0.5, "max_delta": 1.2,
        "wd": 5e-2, "w_bce": 0.8, "w_fa": 1.0, "w_early": 1.0, "w_pos_top1": 0.4, "w_rank": 0.4,
        "rank_margin": 1.0, "label_smoothing": 0.03,
    },
    "LSTR-MIL-gentle": {
        "d_model": 32, "n_heads": 2, "short_window": 3, "dropout": 0.5, "max_delta": 0.8,
        "wd": 8e-2, "w_bce": 0.6, "w_fa": 1.2, "w_early": 1.2, "w_pos_top1": 0.3, "w_rank": 0.3,
        "rank_margin": 1.0, "label_smoothing": 0.03,
    },
}


def _prob_to_logit(p: float, eps: float = 1e-6) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return float(math.log(pc / (1.0 - pc)))


def _extract_features_for_video(
    video_path: Path,
    model: torch.nn.Module,
    model_name: str,
    meta: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, list[float], list[float]]:
    """Estrae feature causali `(T, D)` e timestamp `[t0], [t1]` per chunk sequenziali 3.2s."""
    cfg = meta.get("config", {})
    clip_len = int(cfg.get("clip_len", config.CLIP_LEN))
    target_fps = float(cfg.get("target_fps", config.TARGET_FPS))
    img_size = int(cfg.get("img_size", meta.get("img_size", config.IMG_SIZE)))
    stride_sec = float(cfg.get("stride_sec", config.STRIDE_SEC))
    stride_steps = max(1, int(round(stride_sec * target_fps)))
    mean_t = torch.tensor(meta.get("mean", cfg.get("mean", config.MEAN)), dtype=torch.float32).view(3, 1, 1, 1)
    std_t = torch.tensor(meta.get("std", cfg.get("std", config.STD)), dtype=torch.float32).view(3, 1, 1, 1)

    first_param = next(model.parameters(), None)
    param_dtype = first_param.dtype if (first_param is not None and first_param.is_floating_point()) else torch.float32
    use_amp = device.type == "cuda"

    def _run_clip(frames_rgb: list[np.ndarray]) -> torch.Tensor:
        arr = np.stack(frames_rgb, axis=0)
        x = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous().float().div_(255.0)
        x = ((x - mean_t) / std_t).unsqueeze(0).to(device, non_blocking=(device.type == "cuda"))
        if x.dtype != param_dtype:
            x = x.to(dtype=param_dtype)
        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            feat, _ = extract_features_and_logit(model, model_name, x)
        return feat.squeeze(0).detach().to(device="cpu", dtype=torch.float16)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = 30.0

    frame_buf: deque[np.ndarray] = deque(maxlen=clip_len)
    time_buf: deque[float] = deque(maxlen=clip_len)
    feats: list[torch.Tensor] = []
    t_starts: list[float] = []
    t_ends: list[float] = []
    next_sample_t = 0.0
    samples_since_eval = 0
    last_timestamp = 0.0
    frame_idx = 0

    try:
        while True:
            if not cap.grab():
                break
            ts = frame_idx / fps
            last_timestamp = ts
            frame_idx += 1
            frame_bgr = None

            while ts + 1e-6 >= next_sample_t:
                if frame_bgr is None:
                    ok, frame_bgr = cap.retrieve()
                    if not ok or frame_bgr is None:
                        break
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_buf.append(cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA))
                time_buf.append(ts)
                samples_since_eval += 1
                next_sample_t += 1.0 / target_fps

                if len(time_buf) == clip_len and samples_since_eval >= stride_steps:
                    t0 = float(time_buf[0])
                    t1 = float(max(t0 + clip_len / target_fps, ts))
                    feats.append(_run_clip(list(frame_buf)))
                    t_starts.append(t0)
                    t_ends.append(t1)
                    samples_since_eval = 0
    finally:
        cap.release()

    if len(time_buf) > 0 and (len(feats) == 0 or samples_since_eval >= max(1, clip_len // 3)):
        frames = list(frame_buf)
        while len(frames) < clip_len:
            frames.append(frames[-1])
        feats.append(_run_clip(frames))
        t_starts.append(float(time_buf[0]))
        t_ends.append(float(last_timestamp))

    return torch.stack(feats, dim=0), t_starts, t_ends


def extract_or_load_oad_features(
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Carica da cache o estrae feature OOF (V-JEPA 2 + VideoMAE-v4) per tutti i 400 video di train/."""
    if args.cache_file.is_file() and not args.recompute:
        data = torch.load(args.cache_file, map_location="cpu", weights_only=False)
        print(f"[OAD] Riuso cache feature OOF: {args.cache_file} ({len(data)} video).")
        return data

    records = load_video_records(config.TRAIN_DIR)  # SOLO train/: val/ mai toccato
    folds = make_stratified_folds(records, args.folds, args.seed)
    cache: dict[str, dict[str, Any]] = {}

    for k in range(args.folds):
        held_out = folds[k]
        vj_ckpt = args.vj_dir / f"fold{k}.pt"
        vm_ckpt = args.vm_dir / f"fold{k}.pt"
        vj_tz_fp = args.vj_dir / f"tta_zoom_fold{k}.json"
        vm_oof_fp = args.vm_dir / f"oof_fold{k}.json"
        for p in (vj_ckpt, vm_ckpt, vj_tz_fp, vm_oof_fp):
            if not p.is_file():
                raise FileNotFoundError(f"File mancante per OAD fold {k}: {p}")

        vj_tz = json.loads(vj_tz_fp.read_text(encoding="utf-8"))
        vm_oof = json.loads(vm_oof_fp.read_text(encoding="utf-8"))

        print(f"\n[OAD Fold {k}] estraggo feature V-JEPA 2 ({len(held_out)} video)...")
        m_vj, meta_vj = load_checkpoint(vj_ckpt, device=device, half=args.fp16)
        m_vj.eval()
        feats_vj: dict[str, tuple[torch.Tensor, list[float], list[float]]] = {}
        try:
            for idx, rec in enumerate(held_out, 1):
                feats_vj[rec.stem] = _extract_features_for_video(
                    rec.video_path, m_vj, str(meta_vj["model_name"]), meta_vj, device
                )
                if idx % 20 == 0 or idx == len(held_out):
                    print(f"    VJ {idx}/{len(held_out)} video...")
        finally:
            del m_vj
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print(f"[OAD Fold {k}] estraggo feature VideoMAE-v4 ({len(held_out)} video)...")
        m_vm, meta_vm = load_checkpoint(vm_ckpt, device=device, half=args.fp16)
        m_vm.eval()
        feats_vm: dict[str, tuple[torch.Tensor, list[float], list[float]]] = {}
        try:
            for idx, rec in enumerate(held_out, 1):
                feats_vm[rec.stem] = _extract_features_for_video(
                    rec.video_path, m_vm, str(meta_vm["model_name"]), meta_vm, device
                )
                if idx % 20 == 0 or idx == len(held_out):
                    print(f"    VM {idx}/{len(held_out)} video...")
        finally:
            del m_vm
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for rec in held_out:
            s = rec.stem
            fvj, t0s, t1s = feats_vj[s]
            fvm, _, _ = feats_vm[s]
            pvj_rows = vj_tz[s]
            pvm_rows = vm_oof[s]
            n = min(len(fvj), len(fvm), len(pvj_rows), len(pvm_rows))
            p_vj = [
                combine_tta_zoom_prob(
                    r[2], r[3], r[4], r[5], zoom_weight=args.zoom_weight, zoom_gate=args.zoom_gate
                )
                for r in pvj_rows[:n]
            ]
            p_vm = [float(r[2]) for r in pvm_rows[:n]]
            cache[s] = {
                "feat_vj": fvj[:n].clone(),
                "feat_vm": fvm[:n].clone(),
                "p_vj": torch.tensor(p_vj, dtype=torch.float32),
                "p_vm": torch.tensor(p_vm, dtype=torch.float32),
                "t_starts": [float(x) for x in t0s[:n]],
                "t_ends": [float(x) for x in t1s[:n]],
                "fold": int(k),
            }

    args.cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp = args.cache_file.with_suffix(".tmp.pt")
    torch.save(cache, tmp_fp)
    tmp_fp.replace(args.cache_file)
    print(f"\n[OAD] Salvate feature OOF per {len(cache)} video in {args.cache_file}")
    return cache


def train_oad_model(
    tr_stems: list[str],
    data: dict[str, dict[str, Any]],
    gt: dict[str, Any],
    dim_a: int,
    dim_b: int,
    seed: int,
    epochs: int,
    batch_videos: int,
    lr: float,
    device: torch.device,
    cfg: dict[str, Any],
    verbose: bool = False,
) -> CausalLSTRHead:
    """Addestra un modello ``CausalLSTRHead`` con EMA 0.95 su ``tr_stems`` e lo restituisce in eval."""
    torch.manual_seed(seed)
    rng = random.Random(seed)

    model = CausalLSTRHead(
        dim_a=dim_a,
        dim_b=dim_b,
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        short_window=int(cfg["short_window"]),
        dropout=float(cfg["dropout"]),
        max_delta=float(cfg["max_delta"]),
    ).to(device)
    ema_state = copy.deepcopy(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg["wd"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    for ep in range(1, epochs + 1):
        model.train()
        order = list(tr_stems)
        rng.shuffle(order)
        loss_sum = 0.0
        n_steps = 0
        for i in range(0, len(order), batch_videos):
            batch_stems = order[i : i + batch_videos]
            opt.zero_grad(set_to_none=True)
            seq_logits: list[torch.Tensor] = []
            seq_meta: list[dict[str, Any]] = []
            for s in batch_stems:
                item = data[s]
                fa = item["feat_vj"].to(device=device, dtype=torch.float32).unsqueeze(0)
                fb = item["feat_vm"].to(device=device, dtype=torch.float32).unsqueeze(0)
                za = torch.tensor(
                    [_prob_to_logit(float(p)) for p in item["p_vj"].tolist()],
                    device=device,
                    dtype=torch.float32,
                ).unsqueeze(0)
                zb = torch.tensor(
                    [_prob_to_logit(float(p)) for p in item["p_vm"].tolist()],
                    device=device,
                    dtype=torch.float32,
                ).unsqueeze(0)
                z_out = model(fa, fb, za, zb).squeeze(0)
                info = gt[s]
                is_pos = str(info.get("label", "false")).lower() == "true"
                seq_logits.append(z_out)
                seq_meta.append(
                    {
                        "t_starts": item["t_starts"],
                        "t_ends": item["t_ends"],
                        "is_pos": is_pos,
                        "onset": float(info.get("timestamp", -1.0)) if is_pos else -1.0,
                    }
                )
            loss = compute_oad_mil_loss(
                seq_logits,
                seq_meta,
                w_bce=float(cfg["w_bce"]),
                w_fa=float(cfg["w_fa"]),
                w_early=float(cfg["w_early"]),
                w_pos_top1=float(cfg["w_pos_top1"]),
                w_rank=float(cfg["w_rank"]),
                rank_margin=float(cfg["rank_margin"]),
                label_smoothing=float(cfg["label_smoothing"]),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            decay = 0.95
            with torch.no_grad():
                msd = model.state_dict()
                for key in ema_state:
                    if ema_state[key].is_floating_point():
                        ema_state[key].mul_(decay).add_(msd[key], alpha=1.0 - decay)
                    else:
                        ema_state[key].copy_(msd[key])
            loss_sum += float(loss.detach().item())
            n_steps += 1
        sched.step()
        if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(f"  [OAD-Full ep {ep:02d}/{epochs:02d}] loss={loss_sum / max(1, n_steps):.4f}")

    model.load_state_dict(ema_state)
    model.eval()
    return model


def train_full_oad_checkpoint(
    args: argparse.Namespace,
    data: dict[str, dict[str, Any]],
    gt: dict[str, Any],
    device: torch.device,
) -> Path:
    """Esegue il full-train di una variante OAD su tutti i video di ``train/`` e salva ``.pt`` offline."""
    if args.full_variant not in OAD_VARIANTS:
        raise ValueError(f"Variante OAD non supportata: {args.full_variant}. Scelte: {list(OAD_VARIANTS)}")
    stems_all = sorted(s for s in data if s in gt)
    first_item = data[stems_all[0]]
    dim_a = int(first_item["feat_vj"].shape[-1])
    dim_b = int(first_item["feat_vm"].shape[-1])
    cfg = OAD_VARIANTS[args.full_variant]

    print(
        f"\n[OAD Full-Train] variante={args.full_variant} | video={len(stems_all)} (solo train/, val/ intoccato) "
        f"| dim_a={dim_a} dim_b={dim_b} | epochs={args.epochs} lr={args.lr} bs={args.batch_videos}"
    )
    model = train_oad_model(
        tr_stems=stems_all,
        data=data,
        gt=gt,
        dim_a=dim_a,
        dim_b=dim_b,
        seed=args.seed,
        epochs=args.epochs,
        batch_videos=args.batch_videos,
        lr=args.lr,
        device=device,
        cfg=cfg,
        verbose=True,
    )
    meta = {
        "variant": args.full_variant,
        "config": dict(cfg),
        "train_videos": len(stems_all),
        "zoom_weight": float(args.zoom_weight),
        "zoom_gate": float(args.zoom_gate),
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "batch_videos": int(args.batch_videos),
        "seed": int(args.seed),
        "dim_a": dim_a,
        "dim_b": dim_b,
    }
    out_path = save_oad_checkpoint(args.save_full_ckpt, model, meta=meta)
    n_params = sum(p.numel() for p in model.parameters())
    size_bytes = out_path.stat().st_size
    size_str = f"{size_bytes / 1024:.1f} KiB" if size_bytes < 1024 * 1024 else f"{size_bytes / (1024 ** 2):.2f} MiB"
    print(f"[OAD Full-Train] Salvato {out_path} ({n_params:,} params, {size_str}).")
    return out_path


def _run_one_oad_variant(
    name: str,
    data: dict[str, dict[str, Any]],
    gt: dict[str, Any],
    folds: int,
    seed: int,
    epochs: int,
    batch_videos: int,
    lr: float,
    device: torch.device,
    cfg: dict[str, Any],
) -> tuple[Chunks, dict[str, int]]:
    stems_all = sorted(s for s in data if s in gt)
    first_item = data[stems_all[0]]
    dim_a = int(first_item["feat_vj"].shape[-1])
    dim_b = int(first_item["feat_vm"].shape[-1])

    oof_chunks: Chunks = {}
    fold_of: dict[str, int] = {s: int(data[s]["fold"]) for s in stems_all}

    for k in range(folds):
        tr_stems = [s for s in stems_all if fold_of[s] != k]
        va_stems = [s for s in stems_all if fold_of[s] == k]

        model = train_oad_model(
            tr_stems=tr_stems,
            data=data,
            gt=gt,
            dim_a=dim_a,
            dim_b=dim_b,
            seed=seed + k,
            epochs=epochs,
            batch_videos=batch_videos,
            lr=lr,
            device=device,
            cfg=cfg,
            verbose=False,
        )
        with torch.inference_mode():
            for s in va_stems:
                item = data[s]
                fa = item["feat_vj"].to(device=device, dtype=torch.float32).unsqueeze(0)
                fb = item["feat_vm"].to(device=device, dtype=torch.float32).unsqueeze(0)
                za = torch.tensor(
                    [_prob_to_logit(float(p)) for p in item["p_vj"].tolist()],
                    device=device,
                    dtype=torch.float32,
                ).unsqueeze(0)
                zb = torch.tensor(
                    [_prob_to_logit(float(p)) for p in item["p_vm"].tolist()],
                    device=device,
                    dtype=torch.float32,
                ).unsqueeze(0)
                probs = torch.sigmoid(model(fa, fb, za, zb).squeeze(0)).cpu().tolist()
                oof_chunks[s] = [
                    (float(t0), float(t1), float(p))
                    for t0, t1, p in zip(item["t_starts"], item["t_ends"], probs)
                ]

    print(f"  [{name}] completati {folds} fold OOF ({len(oof_chunks)} video).")
    return oof_chunks, fold_of


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OAD causale LSTR-lite + MIL Ranking Loss (5-fold CV OOF su train/)")
    p.add_argument("--vj-dir", type=Path, default=Path("results_cv/vjepa2_vitl_ssv2_v4"))
    p.add_argument("--vm-dir", type=Path, default=Path("results_cv/videomae_base_ssv2_v4_llrd"))
    p.add_argument("--cache-file", type=Path, default=Path("results_cv/oad_e19_features.pt"))
    p.add_argument("--zoom-weight", type=float, default=0.25)
    p.add_argument("--zoom-gate", type=float, default=8.0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-videos", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--save-full-ckpt",
        type=Path,
        default=None,
        help="Esegue il full-train su tutti i video cached di train/ e salva checkpoint offline .pt",
    )
    p.add_argument(
        "--full-variant",
        type=str,
        default="LSTR-MIL-d48",
        choices=list(OAD_VARIANTS),
        help="Variante OAD da usare per --save-full-ckpt (default: LSTR-MIL-d48)",
    )
    p.add_argument(
        "--also-run-cv",
        action="store_true",
        help="Con --save-full-ckpt riesegue comunque la 5-fold CV OOF",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = extract_or_load_oad_features(args, device)
    gt = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))

    if args.save_full_ckpt is not None:
        train_full_oad_checkpoint(args, data, gt, device)
        if not args.also_run_cv:
            return

    from eval_tta_zoom import _detailed_summary, _row_day_night

    fold_of: dict[str, int] = {s: int(data[s]["fold"]) for s in data if s in gt}
    base_e19: Chunks = {
        s: [
            (
                float(t0),
                float(t1),
                0.5 * float(pvj) + 0.5 * float(pvm),
            )
            for t0, t1, pvj, pvm in zip(
                item["t_starts"], item["t_ends"], item["p_vj"].tolist(), item["p_vm"].tolist()
            )
        ]
        for s, item in data.items()
        if s in gt
    }

    eval_thrs = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
    print(f"\n=== BASELINE E19 (50/50 VJ[Z{args.zoom_weight:.2f}]+VM-v4, n={len(base_e19)}) ===")
    for thr in (0.45, 0.50, 0.55):
        print(" ", _row_day_night(f"E19 @{thr:.2f}", evaluate_pooled(base_e19, gt, thr)))

    variants: list[tuple[str, dict[str, Any]]] = list(OAD_VARIANTS.items())

    report_variants: dict[str, Any] = {}
    best_cand: tuple[tuple[float, float], str, Chunks, float] | None = None
    for name, cfg in variants:
        print(f"\n=== {name} ===")
        oof, _ = _run_one_oad_variant(
            name, data, gt, args.folds, args.seed, args.epochs, args.batch_videos, args.lr, device, cfg
        )
        rows = []
        for thr in eval_thrs:
            evals = evaluate_pooled(oof, gt, thr)
            print(" ", _row_day_night(f"{name} @{thr:.2f}", evals))
            m = _metrics(evals)
            rows.append({"threshold": thr, "metrics": m})
            d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
            cand = ((float(m["f1"]), -d_val), name, oof, thr)
            if best_cand is None or cand[0] > best_cand[0]:
                best_cand = cand
        report_variants[name] = {"config": cfg, "rows": rows}

    best_blend_cand: tuple[tuple[float, float], str, Chunks, float] | None = None
    if best_cand is not None:
        best_lstr_name, best_lstr_oof = best_cand[1], best_cand[2]
        blend_e19_oad: Chunks = {
            s: [
                (
                    float(base_e19[s][i][0]),
                    float(base_e19[s][i][1]),
                    0.5 * float(base_e19[s][i][2]) + 0.5 * float(best_lstr_oof[s][i][2]),
                )
                for i in range(min(len(base_e19[s]), len(best_lstr_oof[s])))
            ]
            for s in sorted(set(base_e19) & set(best_lstr_oof))
        }
        print(f"\n=== BLEND 50/50 E19 + {best_lstr_name} ===")
        blend_rows = []
        for thr in (0.45, 0.50, 0.55, 0.60):
            evals = evaluate_pooled(blend_e19_oad, gt, thr)
            print(" ", _row_day_night(f"E19+{best_lstr_name} @{thr:.2f}", evals))
            m = _metrics(evals)
            blend_rows.append({"threshold": thr, "metrics": m})
            d_val = float(m["delay_abs_mean"]) if m["delay_abs_mean"] is not None else 99.0
            cand = ((float(m["f1"]), -d_val), f"E19+{best_lstr_name}", blend_e19_oad, thr)
            if best_blend_cand is None or cand[0] > best_blend_cand[0]:
                best_blend_cand = cand
        report_variants[f"blend_E19_{best_lstr_name}"] = {"rows": blend_rows}

    base_sum = _detailed_summary("Baseline E19 (50/50)", base_e19, gt, fold_of, args.folds, 0.50, args.bootstrap)
    best_sum = None
    if best_cand is not None:
        best_sum = _detailed_summary(
            f"Miglior OAD ({best_cand[1]})", best_cand[2], gt, fold_of, args.folds, best_cand[3], args.bootstrap
        )
    if best_blend_cand is not None and (best_cand is None or best_blend_cand[0] > best_cand[0]):
        best_sum = _detailed_summary(
            f"Miglior Blend ({best_blend_cand[1]})",
            best_blend_cand[2],
            gt,
            fold_of,
            args.folds,
            best_blend_cand[3],
            args.bootstrap,
        )

    out_fp = Path("results_cv/oad_e19_cv_report.json")
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(
        json.dumps({"baseline_e19": base_sum, "variants": report_variants, "best": best_sum}, indent=2),
        encoding="utf-8",
    )
    print(f"\nReport salvato in: {out_fp}")


if __name__ == "__main__":
    main()
