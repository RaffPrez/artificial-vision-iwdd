"""Estrazione Actor-Centric Crop-Tube e fine-tuning di UN SOLO modello (YOLO + ByteTrack + S3D).

Usa lo stesso split stratificato 80/20 di dataset/train/ (320 train / 80 holdout) per
confronti 100% onesti con E01..E08. Non modifica mai dataset/.

Uso su Colab (GPU):
    python -u train_tube.py \
      --model s3d \
      --yolo-weights yolov8n.pt \
      --cache-dir /content/tube_cache \
      --output weights/s3d_tube.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

import config
from src.crop_tube import build_chunk_tubes, crop_clip_to_roi
from src.dataset import VideoRecord, load_video_records, split_records_stratified
from src.detector_tracker import ActorDetectorTracker
from src.model import (
    MODEL_REGISTRY,
    build_action_model,
    count_parameters,
    get_optimizer_param_groups,
    load_checkpoint,
    save_checkpoint,
    set_trainable_stage,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _decode_video_with_tracks(
    video_path: Path,
    detector: ActorDetectorTracker,
    target_fps: float = config.TARGET_FPS,
) -> tuple[list[np.ndarray], list[list[Any]], list[float]]:
    """Decodifica un video a 5 fps con grab/retrieve e traccia gli attori con YOLO+ByteTrack."""
    detector.reset()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = 30.0

    frames_rgb: list[np.ndarray] = []
    tracks_list: list[list[Any]] = []
    times: list[float] = []

    next_t = 0.0
    frame_idx = 0
    try:
        while True:
            if not cap.grab():
                break
            t_sec = frame_idx / fps
            frame_idx += 1
            if t_sec + 1e-6 < next_t:
                continue
            ok, frame_bgr = cap.retrieve()
            if not ok or frame_bgr is None:
                break
            tracks = detector.update(frame_bgr)
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            while t_sec + 1e-6 >= next_t:
                frames_rgb.append(rgb)
                tracks_list.append(tracks)
                times.append(t_sec)
                next_t += 1.0 / target_fps
    finally:
        cap.release()

    return frames_rgb, tracks_list, times


def _slice_window(
    frames_rgb: list[np.ndarray],
    tracks_list: list[list[Any]],
    times: list[float],
    start_sec: float,
    clip_len: int = config.CLIP_LEN,
) -> tuple[list[np.ndarray], list[list[Any]]]:
    """Estrae una finestra di esattamente clip_len frame da start_sec (con padding se corto)."""
    if not frames_rgb:
        raise ValueError("Video vuoto")
    start_idx = 0
    for i, t in enumerate(times):
        if t >= start_sec - 1e-3:
            start_idx = i
            break
    else:
        start_idx = max(0, len(frames_rgb) - clip_len)

    end_idx = start_idx + clip_len
    f_win = list(frames_rgb[start_idx:end_idx])
    t_win = list(tracks_list[start_idx:end_idx])
    while len(f_win) < clip_len:
        f_win.append(f_win[-1])
        t_win.append(t_win[-1])
    return f_win, t_win


def extract_tube_cache(
    records: list[VideoRecord],
    split_name: str,
    cache_dir: Path,
    detector: ActorDetectorTracker,
    img_size: int = 224,
    tube_scale: float = 2.4,
) -> list[dict[str, Any]]:
    """Estrae e salva su disco (cache .npy) i tubi attore + full-frame per train o holdout."""
    split_dir = cache_dir / f"{split_name}_s{img_size}"
    manifest_path = split_dir / "manifest.json"
    if manifest_path.is_file():
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        if items and all((split_dir / it["file"]).is_file() for it in items[:5]):
            print(f"[Cache] Riuso {len(items)} tubi gia' estratti in {split_dir}")
            return items

    split_dir.mkdir(parents=True, exist_ok=True)
    clip_sec = config.CLIP_LEN / config.TARGET_FPS
    items: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, rec in enumerate(records, 1):
        frames_rgb, tracks_list, times = _decode_video_with_tracks(rec.video_path, detector)
        if not frames_rgb:
            continue
        dur = times[-1]
        h, w = frames_rgb[0].shape[:2]

        def _save_clip(clip_frames: list[np.ndarray], label: int, kind: str, tag: str) -> None:
            fname = f"{rec.stem}_{kind}_{tag}.npy"
            arr = np.stack(clip_frames, axis=0).astype(np.uint8)  # (16, H, W, 3)
            np.save(split_dir / fname, arr)
            items.append(
                {
                    "file": fname,
                    "stem": rec.stem,
                    "label": int(label),
                    "kind": kind,
                    "event_type": rec.event_type,
                    "time_of_day": rec.time_of_day,
                }
            )

        if rec.is_positive:
            g = float(rec.onset)
            # 2 finestre positive attorno a g (in train), 1 finestra centrata su g (in holdout)
            pos_starts = [max(0.0, min(g - 0.4, max(0.0, dur - clip_sec)))]
            if split_name == "train" and dur >= g + 2.2:
                s2 = max(0.0, min(g + 0.5, max(0.0, dur - clip_sec)))
                if abs(s2 - pos_starts[0]) >= 0.4:
                    pos_starts.append(s2)

            for wi, st in enumerate(pos_starts):
                f_win, t_win = _slice_window(frames_rgb, tracks_list, times, st)
                tubes = build_chunk_tubes(
                    f_win, t_win, max_actors=2, scale=tube_scale, include_full_frame=False
                )
                # Top-1 attore piu' attivo/in movimento nella finestra positiva
                top_tube = tubes[0]
                _save_clip(crop_clip_to_roi(f_win, top_tube.roi, img_size), 1, "pos_tube", f"w{wi}")
                # Anche full-frame (cosi' lo stesso modello gestisce sia zoom che fallback full-frame)
                if wi == 0:
                    _save_clip(crop_clip_to_roi(f_win, (0, 0, w, h), img_size), 1, "pos_full", f"w{wi}")

            # Hard negative pre-g (prima dell'abbandono: persone/furgoni che arrivano ma non buttano ancora!)
            max_neg_end = g - 0.5
            if max_neg_end >= clip_sec:
                neg_starts = [max(0.0, max_neg_end - clip_sec)]
                if split_name == "train" and max_neg_end >= 2.0 * clip_sec:
                    neg_starts.append(0.0)
                for wi, st in enumerate(neg_starts):
                    f_win, t_win = _slice_window(frames_rgb, tracks_list, times, st)
                    tubes = build_chunk_tubes(
                        f_win, t_win, max_actors=2, scale=tube_scale, include_full_frame=False
                    )
                    for ti, tb in enumerate(tubes[:2]):
                        _save_clip(crop_clip_to_roi(f_win, tb.roi, img_size), 0, "hneg_tube", f"w{wi}_t{ti}")
                    if wi == 0:
                        _save_clip(crop_clip_to_roi(f_win, (0, 0, w, h), img_size), 0, "hneg_full", f"w{wi}")
        else:
            # Video normale: estrai tubi di attori che camminano/guidano normalmente + full-frame
            norm_starts = [0.0]
            if dur >= 2.0 * clip_sec:
                norm_starts.append(max(0.0, 0.5 * (dur - clip_sec)))
            if split_name == "train" and dur >= 3.0 * clip_sec:
                norm_starts.append(max(0.0, dur - clip_sec))

            for wi, st in enumerate(norm_starts[: (2 if split_name == "train" else 1)]):
                f_win, t_win = _slice_window(frames_rgb, tracks_list, times, st)
                tubes = build_chunk_tubes(
                    f_win, t_win, max_actors=2, scale=tube_scale, include_full_frame=False
                )
                for ti, tb in enumerate(tubes[:2]):
                    _save_clip(crop_clip_to_roi(f_win, tb.roi, img_size), 0, "norm_tube", f"w{wi}_t{ti}")
                if wi == 0:
                    _save_clip(crop_clip_to_roi(f_win, (0, 0, w, h), img_size), 0, "norm_full", f"w{wi}")

        if idx % 40 == 0 or idx == len(records):
            el = time.perf_counter() - t0
            print(f"  [{split_name}] estratti {idx}/{len(records)} video ({len(items)} tubi, {el:.1f}s)")

    manifest_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    n_pos = sum(1 for it in items if it["label"] == 1)
    n_neg = len(items) - n_pos
    print(f"[Cache {split_name}] Completata: {len(items)} clip totali ({n_pos} pos / {n_neg} neg)")
    return items


class TubeClipDataset(Dataset):
    """Dataset PyTorch sui Crop-Tube salvati in cache con augmentation coerente su 16 frame."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        split_dir: Path,
        img_size: int,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        augment: bool = False,
    ) -> None:
        self.items = items
        self.split_dir = split_dir
        self.augment = augment
        self.mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1)
        self.std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1)

        if augment:
            self.spatial_tf = T.Compose(
                [
                    T.RandomResizedCrop(
                        size=(img_size, img_size),
                        scale=(0.75, 1.0),
                        ratio=(0.85, 1.15),
                        antialias=True,
                    ),
                    T.RandomHorizontalFlip(p=0.5),
                    T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
                ]
            )
        else:
            self.spatial_tf = None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        it = self.items[idx]
        arr = np.load(self.split_dir / it["file"])  # (T, H, W, 3) uint8
        # In torchvision v2, (T, C, H, W) applica la stessa trasformazione a tutti i T frame
        clip = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()  # (T, 3, H, W) uint8
        if self.spatial_tf is not None:
            clip = self.spatial_tf(clip)
            # Simulazione low-light/notte per robustezza OOD
            if random.random() < (0.20 if it["label"] == 0 else 0.12):
                clip_f = clip.float().div_(255.0)
                gamma = random.uniform(1.4, 2.3)
                clip_f = torch.clamp(clip_f, 1e-4, 1.0).pow(gamma)
                if random.random() < 0.5:
                    gray = clip_f.mean(dim=1, keepdim=True)
                    clip_f = gray.repeat(1, 3, 1, 1)
                clip_t = clip_f.permute(1, 0, 2, 3).contiguous()  # (3, T, H, W)
            else:
                clip_t = clip.float().div_(255.0).permute(1, 0, 2, 3).contiguous()
        else:
            clip_t = clip.float().div_(255.0).permute(1, 0, 2, 3).contiguous()

        clip_t = (clip_t - self.mean_t) / self.std_t
        label = torch.tensor(float(it["label"]), dtype=torch.float32)
        return clip_t, label


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    n_samples = 0
    tp = fp = fn = 0
    use_amp = device.type == "cuda"

    for x, y in loader:
        x = x.to(device, non_blocking=use_amp)
        y = y.to(device, non_blocking=use_amp)
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x).reshape(-1)
            loss = criterion(logits, y)

        if is_train:
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        n_samples += bs
        preds = (torch.sigmoid(logits.detach()) >= 0.5).long()
        yt = y.long()
        tp += int(((preds == 1) & (yt == 1)).sum().item())
        fp += int(((preds == 1) & (yt == 0)).sum().item())
        fn += int(((preds == 0) & (yt == 1)).sum().item())

    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"loss": total_loss / max(1, n_samples), "p": p, "r": r, "f1": f1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training Actor-Centric Crop-Tube (YOLO+ByteTrack+Action)")
    parser.add_argument("--model", type=str, default="s3d", choices=sorted(MODEL_REGISTRY.keys()))
    parser.add_argument("--init-weights", type=Path, default=None, help="Opzionale: warm-start da .pt v2 (es. weights/s3d_v2.pt)")
    parser.add_argument("--yolo-weights", type=str, default="yolov8n.pt")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml")
    parser.add_argument("--tube-scale", type=float, default=2.4)
    parser.add_argument("--cache-dir", type=Path, default=Path("cache_tubes"))
    parser.add_argument("--output", type=Path, default=config.WEIGHTS_DIR / "s3d_tube.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs-head", type=int, default=4)
    parser.add_argument("--epochs-ft", type=int, default=16)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=1.0,
        help="Peso classe positiva nella BCE (default 1.0 per evitare falsi allarmi su multi-tubo; <=0 usa auto n_neg/n_pos)",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-videos", type=int, default=None, help="Limita numero video (smoke test)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _seed_everything(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spec = MODEL_REGISTRY[args.model]
    img_size = int(spec.img_size)
    mean = tuple(spec.mean)
    std = tuple(spec.std)
    print(f"Device: {device} | Modello Tube: {args.model} ({img_size}x{img_size}) | YOLO: {args.yolo_weights}")

    all_recs = load_video_records(config.TRAIN_DIR)
    train_recs, hold_recs = split_records_stratified(
        all_recs, holdout_frac=config.HOLDOUT_FRAC, seed=config.SEED
    )
    if args.max_videos is not None:
        train_recs = train_recs[: args.max_videos]
        hold_recs = hold_recs[: max(4, args.max_videos // 4)]

    detector = ActorDetectorTracker(
        weights=args.yolo_weights,
        tracker=args.tracker,
        device="0" if device.type == "cuda" else "cpu",
    )
    train_items = extract_tube_cache(train_recs, "train", args.cache_dir, detector, img_size, args.tube_scale)
    hold_items = extract_tube_cache(hold_recs, "holdout", args.cache_dir, detector, img_size, args.tube_scale)
    del detector
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_ds = TubeClipDataset(train_items, args.cache_dir / f"train_s{img_size}", img_size, mean, std, augment=True)
    hold_ds = TubeClipDataset(hold_items, args.cache_dir / f"holdout_s{img_size}", img_size, mean, std, augment=False)

    n_pos = sum(1 for it in train_items if it["label"] == 1)
    n_neg = max(1, len(train_items) - n_pos)
    pw_val = float(args.pos_weight) if args.pos_weight > 0 else min(3.5, n_neg / max(1, n_pos))
    pos_weight = torch.tensor([pw_val], dtype=torch.float32, device=device)
    print(f"Tubi train: {len(train_items)} ({n_pos} pos / {n_neg} neg, pos_weight={pos_weight.item():.2f}) | holdout: {len(hold_items)}")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin, drop_last=False)
    hold_loader = DataLoader(hold_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    if args.init_weights is not None and args.init_weights.is_file():
        print(f"Warm-start dai pesi: {args.init_weights}")
        model, _ = load_checkpoint(args.init_weights, device=device)
    else:
        model, _ = build_action_model(args.model, pretrained=True)
        model = model.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_loss = float("inf")
    best_meta: dict[str, Any] = {}

    def _save_best(stage: str, epoch: int, vm: dict[str, float]) -> None:
        nonlocal best_val_loss, best_meta
        if vm["loss"] < best_val_loss:
            best_val_loss = vm["loss"]
            best_meta = {
                "model_name": args.model,
                "img_size": img_size,
                "mean": mean,
                "std": std,
                "tube_mode": True,
                "tube_scale": args.tube_scale,
                "yolo_weights": args.yolo_weights,
                "best_stage": stage,
                "best_epoch": epoch,
                "best_val_loss": vm["loss"],
                "best_val_f1": vm["f1"],
                "config": {
                    "clip_len": config.CLIP_LEN,
                    "target_fps": config.TARGET_FPS,
                    "stride_sec": config.STRIDE_SEC,
                    "img_size": img_size,
                    "mean": mean,
                    "std": std,
                },
            }
            save_checkpoint(
                path=args.output,
                model=model,
                model_name=args.model,
                num_classes=1,
                dropout=0.3,
                config_dict={
                    "clip_len": config.CLIP_LEN,
                    "target_fps": config.TARGET_FPS,
                    "stride_sec": config.STRIDE_SEC,
                    "img_size": img_size,
                    "mean": mean,
                    "std": std,
                },
                extra=best_meta,
            )

    # Stadio A: Head warm-up
    set_trainable_stage(model, args.model, "head")
    tr_p, tot_p = count_parameters(model)
    print(f"\n--- Stadio A (head warm-up) | params: {tr_p:,}/{tot_p:,} ---")
    opt_a = torch.optim.AdamW(
        get_optimizer_param_groups(
            model,
            args.model,
            backbone_lr=args.lr_backbone,
            head_lr=args.lr_head,
            weight_decay=args.weight_decay,
        )
    )
    for ep in range(1, args.epochs_head + 1):
        t0 = time.perf_counter()
        tm = _run_epoch(model, train_loader, criterion, device, opt_a, scaler)
        vm = _run_epoch(model, hold_loader, criterion, device)
        _save_best("StageA", ep, vm)
        print(
            f"[StageA {ep:02d}/{args.epochs_head:02d}] "
            f"train_loss={tm['loss']:.4f} f1={tm['f1']:.3f} | "
            f"val_loss={vm['loss']:.4f} f1={vm['f1']:.3f} P={vm['p']:.3f} R={vm['r']:.3f} "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    # Stadio B: Fine-tuning selettivo
    set_trainable_stage(model, args.model, "partial")
    tr_p, tot_p = count_parameters(model)
    print(f"\n--- Stadio B (fine-tuning selettivo) | params: {tr_p:,}/{tot_p:,} ---")
    opt_b = torch.optim.AdamW(
        get_optimizer_param_groups(
            model,
            args.model,
            backbone_lr=args.lr_backbone,
            head_lr=args.lr_head * 0.5,
            weight_decay=args.weight_decay,
        )
    )
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, args.epochs_ft))
    no_improve = 0
    for ep in range(1, args.epochs_ft + 1):
        t0 = time.perf_counter()
        tm = _run_epoch(model, train_loader, criterion, device, opt_b, scaler)
        vm = _run_epoch(model, hold_loader, criterion, device)
        sched_b.step()
        prev_best = best_val_loss
        _save_best("StageB", ep, vm)
        if best_val_loss < prev_best:
            no_improve = 0
        else:
            no_improve += 1
        print(
            f"[StageB {ep:02d}/{args.epochs_ft:02d}] "
            f"train_loss={tm['loss']:.4f} f1={tm['f1']:.3f} | "
            f"val_loss={vm['loss']:.4f} f1={vm['f1']:.3f} P={vm['p']:.3f} R={vm['r']:.3f} "
            f"({time.perf_counter() - t0:.1f}s)"
        )
        if no_improve >= args.patience:
            print(f"[StageB] Early stopping all'epoca {ep} (patience={args.patience}).")
            break

    print(f"\nMiglior checkpoint Tube salvato in: {args.output} (val_loss={best_val_loss:.4f})")


if __name__ == "__main__":
    main()
