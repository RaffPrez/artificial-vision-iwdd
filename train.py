"""Fine-tuning graduale in 2 stadi per Action Recognition (locale CPU/GPU e Colab).

Stadio A: warm-up della sola testa finale (backbone congelato).
Stadio B: fine-tuning selettivo dei blocchi profondi + testa con LR differenziato,
CosineAnnealingLR ed early stopping. Salva checkpoint autonomi in weights/.
"""

from __future__ import annotations

import argparse
import copy
import random
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import config
from src.model import (
    DualS3DR2Plus1DFusion,
    MODEL_REGISTRY,
    build_action_model,
    count_parameters,
    get_model_spec,
    get_optimizer_param_groups,
    load_dual_fusion_backbones,
    logits_to_dump_prob,
    save_checkpoint,
    set_trainable_stage,
)


def set_seed(seed: int) -> None:
    """Fissa i seed principali per riproducibilita'."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Media mobile esponenziale dei pesi (ombra non addestrabile per migliore generalizzazione OOD)."""

    def __init__(self, model: nn.Module, decay: float = 0.97) -> None:
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        src = model.state_dict()
        with torch.no_grad():
            for k, v in self.module.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(src[k].detach(), alpha=1.0 - d)
                else:
                    v.copy_(src[k])


def _compute_binary_metrics(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5
) -> dict[str, float]:
    """Calcola accuracy, precision, recall e F1 su batch/epoca binaria o 3-classi (p_dump=1-p_normal)."""
    probs = logits_to_dump_prob(logits)
    preds = (probs >= threshold).long()
    if targets.ndim == 2 and targets.shape[-1] >= 2:
        y_true = ((1.0 - targets[:, 0]) >= 0.5).long()
    else:
        y_true = (targets.reshape(-1) >= 0.5).long()

    tp = int(((preds == 1) & (y_true == 1)).sum().item())
    fp = int(((preds == 1) & (y_true == 0)).sum().item())
    fn = int(((preds == 0) & (y_true == 1)).sum().item())
    total = int(y_true.numel())
    correct = int((preds == y_true).sum().item())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = correct / total if total > 0 else 0.0
    return {"acc": acc, "precision": precision, "recall": recall, "f1": f1}


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    grad_clip: float = 1.0,
    label_smoothing: float = 0.0,
    mixup_alpha: float = 0.0,
    ema: ModelEMA | None = None,
    grad_accum: int = 1,
) -> dict[str, float]:
    """Esegue un'epoca di training (se optimizer != None) o di validazione."""
    is_train = optimizer is not None
    model.train(is_train)
    grad_accum = max(1, int(grad_accum))

    total_loss = 0.0
    total_samples = 0
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    n_batches = len(loader)
    rem = n_batches % grad_accum
    if is_train:
        assert optimizer is not None
        optimizer.zero_grad(set_to_none=True)

    context = torch.enable_grad() if is_train else torch.inference_mode()
    with context:
        for step_idx, (clips, labels) in enumerate(loader, 1):
            clips = clips.to(device, non_blocking=(device.type == "cuda"))
            is_multiclass = labels.ndim == 2 and labels.shape[-1] >= 2
            if is_multiclass:
                targets = labels.float().to(device, non_blocking=(device.type == "cuda"))
                if is_train and label_smoothing > 0.0:
                    k_cls = float(targets.shape[-1])
                    loss_targets = targets * (1.0 - label_smoothing) + (label_smoothing / k_cls)
                else:
                    loss_targets = targets
            else:
                targets = labels.float().view(-1, 1).to(device, non_blocking=(device.type == "cuda"))
                if is_train and label_smoothing > 0.0:
                    loss_targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
                else:
                    loss_targets = targets

            if is_train and mixup_alpha > 0.0 and clips.size(0) >= 2:
                lam = float(torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item())
                perm = torch.randperm(clips.size(0), device=clips.device)
                clips = lam * clips + (1.0 - lam) * clips[perm]
                loss_targets = lam * loss_targets + (1.0 - lam) * loss_targets[perm]

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(clips)
                if is_multiclass:
                    log_probs = F.log_softmax(logits.float(), dim=-1)
                    loss = -(loss_targets * log_probs).sum(dim=-1).mean()
                else:
                    loss = criterion(logits, loss_targets)

            if is_train:
                assert optimizer is not None
                denom = rem if (rem != 0 and step_idx > n_batches - rem) else grad_accum
                is_step = (step_idx % grad_accum == 0) or (step_idx == n_batches)
                scaled_loss = loss / denom
                if scaler is not None and use_amp:
                    scaler.scale(scaled_loss).backward()
                    if is_step:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        if ema is not None:
                            ema.update(model)
                else:
                    scaled_loss.backward()
                    if is_step:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        if ema is not None:
                            ema.update(model)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            all_logits.append(logits.detach().cpu())
            all_targets.append(targets.detach().cpu())

    avg_loss = total_loss / max(1, total_samples)
    metrics = _compute_binary_metrics(torch.cat(all_logits), torch.cat(all_targets))
    metrics["loss"] = avg_loss
    return metrics


def _run_stage(
    stage_label: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    epochs: int,
    device: torch.device,
    use_amp: bool,
    patience: int,
    label_smoothing: float = 0.0,
    eval_init: bool = False,
    on_best: Callable[[dict[str, float]], None] | None = None,
    mixup_alpha: float = 0.0,
    ema_decay: float = 0.0,
    grad_accum: int = 1,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Esegue piu' epoche per uno stadio salvando i pesi migliori (o finali EMA se val_loader=None)."""
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    best_val_loss = float("inf")
    best_metrics: dict[str, float] = {}
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    last_train_m: dict[str, float] = {}

    if eval_init and val_loader is not None:
        init_m = _run_epoch(model, val_loader, criterion, device, use_amp=use_amp)
        best_val_loss = init_m["loss"]
        best_metrics = dict(init_m)
        print(
            f"[{stage_label} 00/{epochs:02d}] (init) "
            f"val_loss={init_m['loss']:.4f} f1={init_m['f1']:.3f} "
            f"P={init_m['precision']:.3f} R={init_m['recall']:.3f}"
        )
        if on_best is not None:
            on_best(best_metrics)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_m = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            label_smoothing=label_smoothing,
            mixup_alpha=mixup_alpha,
            ema=ema,
            grad_accum=grad_accum,
        )
        last_train_m = train_m
        if scheduler is not None:
            scheduler.step()

        dt = time.perf_counter() - t0
        if val_loader is None:
            print(
                f"[{stage_label} {epoch:02d}/{epochs:02d}] "
                f"train_loss={train_m['loss']:.4f} f1={train_m['f1']:.3f} ({dt:.1f}s)"
            )
            continue

        eval_model = ema.module if ema is not None else model
        val_m = _run_epoch(eval_model, val_loader, criterion, device, use_amp=use_amp)
        print(
            f"[{stage_label} {epoch:02d}/{epochs:02d}] "
            f"train_loss={train_m['loss']:.4f} f1={train_m['f1']:.3f} | "
            f"val_loss={val_m['loss']:.4f} f1={val_m['f1']:.3f} "
            f"P={val_m['precision']:.3f} R={val_m['recall']:.3f} ({dt:.1f}s)"
        )

        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            best_metrics = dict(val_m)
            best_state = copy.deepcopy(eval_model.state_dict())
            no_improve = 0
            if on_best is not None:
                if ema is not None:
                    raw_state = copy.deepcopy(model.state_dict())
                    model.load_state_dict(best_state)
                    on_best(best_metrics)
                    model.load_state_dict(raw_state)
                else:
                    on_best(best_metrics)
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"[{stage_label}] Early stopping all'epoca {epoch} (patience={patience}).")
                break

    if val_loader is None and epochs > 0:
        final_model = ema.module if ema is not None else model
        best_state = copy.deepcopy(final_model.state_dict())
        best_metrics = dict(last_train_m)
        model.load_state_dict(best_state)
        if on_best is not None:
            on_best(best_metrics)
    else:
        model.load_state_dict(best_state)
    return best_state, best_metrics


def _build_dry_run_loaders(
    img_size: int, batch_size: int, seed: int
) -> tuple[DataLoader, DataLoader]:
    """Crea un mini-dataset sintetico (B, 3, CLIP_LEN, H, W) per testare la pipeline."""
    gen = torch.Generator().manual_seed(seed)
    n_train, n_val = max(batch_size * 2, 8), max(batch_size, 4)

    def _make_split(n: int) -> TensorDataset:
        clips = torch.randn(n, 3, config.CLIP_LEN, img_size, img_size, generator=gen)
        labels = torch.randint(0, 2, (n,), generator=gen).float()
        return TensorDataset(clips, labels)

    return (
        DataLoader(_make_split(n_train), batch_size=batch_size, shuffle=True),
        DataLoader(_make_split(n_val), batch_size=batch_size, shuffle=False),
    )


def _load_dataloaders(
    args: argparse.Namespace,
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> tuple[DataLoader, DataLoader | None]:
    """Carica i DataLoader reali da src.dataset (o sintetici con --dry-run)."""
    if args.dry_run:
        print(f"[DRY-RUN] Uso clip sintetiche (3 x {config.CLIP_LEN} x {img_size} x {img_size}).")
        return _build_dry_run_loaders(img_size=img_size, batch_size=args.batch_size, seed=args.seed)

    try:
        from src import dataset as dataset_mod
    except Exception as exc:
        raise RuntimeError(f"Impossibile importare src.dataset: {exc}") from exc

    if not hasattr(dataset_mod, "build_dataloaders"):
        raise RuntimeError(
            "src/dataset.py non espone ancora `build_dataloaders(...)` (compito di Persona 1). "
            "Per verificare train.py senza dataset reale, lancia con `--dry-run`."
        )

    teacher_chunks = None
    if args.teacher_dirs and args.kd_alpha > 0.0:
        teacher_chunks = dataset_mod.load_teacher_oof_chunks(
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

    if args.full_train:
        records = dataset_mod.load_video_records(config.TRAIN_DIR)
        if args.max_videos is not None:
            records = dataset_mod._limit_records_balanced(records, max_videos=args.max_videos, seed=args.seed)
        train_ds = dataset_mod.IWDDClipDataset(
            records=records,
            img_size=img_size,
            target_fps=args.target_fps,
            mean=mean,
            std=std,
            is_train=True,
            use_cache=args.use_cache,
            cache_dir=args.cache_dir,
            seed=args.seed,
            pos_per_video=args.pos_per_video,
            teacher_chunks=teacher_chunks,
            kd_alpha=args.kd_alpha,
            balanced_night_aug=args.balanced_night_aug,
            num_classes=args.num_classes,
            motion_crop_prob=args.motion_crop_prob,
            boundary_hard_neg=args.boundary_hard_neg,
        )
        print(f"[Full-Train] Uso tutti i {len(records)} video di dataset/train/ (nessun holdout, val/ intoccato).")
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        return train_loader, None

    return dataset_mod.build_dataloaders(
        batch_size=args.batch_size,
        img_size=img_size,
        num_workers=args.num_workers,
        seed=args.seed,
        holdout_frac=config.HOLDOUT_FRAC,
        use_cache=args.use_cache,
        mean=mean,
        std=std,
        max_videos=args.max_videos,
        cache_dir=args.cache_dir,
        pos_per_video=args.pos_per_video,
        teacher_chunks=teacher_chunks,
        kd_alpha=args.kd_alpha,
        balanced_night_aug=args.balanced_night_aug,
        num_classes=args.num_classes,
        motion_crop_prob=args.motion_crop_prob,
        boundary_hard_neg=args.boundary_hard_neg,
        target_fps=args.target_fps,
    )


def build_stage_b_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs_ft: int,
    warmup_epochs: int = 0,
    eta_min: float = 1e-6,
) -> torch.optim.lr_scheduler.LRScheduler:
    """CosineAnnealingLR con eventuale warmup lineare iniziale sulle prime `warmup_epochs`."""
    if warmup_epochs <= 0 or epochs_ft <= warmup_epochs:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_ft, eta_min=eta_min)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs_ft - warmup_epochs, eta_min=eta_min
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


def _default_output_path(model_name: str, dry_run: bool) -> Path:
    short = model_name.replace("_18", "").replace("_v2_s", "_v2s")
    suffix = "_dryrun.pt" if dry_run else "_v1.pt"
    return config.WEIGHTS_DIR / f"{short}{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning a 2 stadi Action Recognition")
    parser.add_argument("--model", default="r2plus1d_18", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--img-size", type=int, default=None, help="Override lato frame (112/224)")
    parser.add_argument("--target-fps", type=float, default=float(config.TARGET_FPS), help="FPS campionamento clip (5.0 -> 3.2s, 3.0 -> 5.33s)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (es. 2 con batch-size 8)")
    parser.add_argument("--epochs-head", type=int, default=4, help="Epoche Stadio A (solo testa)")
    parser.add_argument("--epochs-ft", type=int, default=15, help="Epoche Stadio B (fine-tuning)")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="LR testa Stadio A")
    parser.add_argument("--backbone-lr", type=float, default=3e-5, help="LR backbone Stadio B")
    parser.add_argument("--ft-head-lr", type=float, default=3e-4, help="LR testa Stadio B")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--unfreeze-blocks", type=int, default=None, help="Numero blocchi profondi da sbloccare in Stage B per VideoMAE (default 4, es. 6)")
    parser.add_argument("--llrd", type=float, default=1.0, help="Layer-wise LR decay per VideoMAE (1.0=off, es. 0.75)")
    parser.add_argument("--warmup-epochs", type=int, default=0, help="Epoche di warmup lineare in Stage B (es. 2)")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--num-classes", type=int, default=1, choices=[1, 3], help="1=binario, 3=normal/static/dynamic")
    parser.add_argument("--motion-crop-prob", type=float, default=0.0, help="Probabilita' motion-crop 55%% in train (es. 0.25)")
    parser.add_argument("--boundary-hard-neg", action="store_true", help="Concentra hard negatives nella fascia di avvicinamento pre-g")
    parser.add_argument("--teacher-tta-zoom", action="store_true", help="Carica soft target KD da tta_zoom_fold*.json se presenti")
    parser.add_argument("--teacher-zoom-weight", type=float, default=0.25, help="Peso zoom usato per i soft target KD del teacher")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing binario in training (es. 0.05 anti-overfit OOD)")
    parser.add_argument("--pos-per-video", type=int, default=1, help="Clip positive campionate per video positivo in train (es. 2 per bilanciare)")
    parser.add_argument("--mixup-alpha", type=float, default=0.0, help="Beta alpha per Video MixUp in Stage B (0=off, es. 0.2)")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Decay EMA dei pesi in Stage B (0=off, es. 0.97)")
    parser.add_argument("--teacher-dirs", type=Path, nargs="+", default=None, help="Cartelle CV del teacher OOF per Knowledge Distillation")
    parser.add_argument("--teacher-weights", type=float, nargs="+", default=None, help="Pesi del teacher (default uguali)")
    parser.add_argument("--kd-alpha", type=float, default=0.0, help="Peso soft-target del teacher in [0, 1] (es. 0.4)")
    parser.add_argument("--kd-temp", type=float, default=1.0, help="Temperatura sui logit del teacher (es. 1.5)")
    parser.add_argument("--balanced-night-aug", action="store_true", help="Applica low-light/IR aug al 25%% sia su positivi che negativi diurni")
    parser.add_argument("--full-train", action="store_true", help="Addestra su 100% di dataset/train/ (400 video, val_loader=None)")
    parser.add_argument("--s3d-weights", type=Path, default=config.WEIGHTS_DIR / "s3d_v2.pt", help="Checkpoint s3d v2 per dual_s3d_r2p1d")
    parser.add_argument("--r2p1d-weights", type=Path, default=config.WEIGHTS_DIR / "r2plus1d_v2.pt", help="Checkpoint r2plus1d v2 per dual_s3d_r2p1d")
    parser.add_argument("--fusion-dim", type=int, default=128, help="Dimensione latente della testa di fusione (dual_s3d_r2p1d)")
    parser.add_argument("--branch-dropout", type=float, default=0.2, help="Probabilita' Branch Dropout in training (dual_s3d_r2p1d)")
    parser.add_argument("--init-s3d-weight", type=float, default=0.6, help="Peso iniziale del gate residuo su S3D (dual_s3d_r2p1d)")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping (0=off)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--use-cache", action="store_true", help="Usa cache frame su disco (Colab)")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Cartella cache (es. su Google Drive)")
    parser.add_argument("--max-videos", type=int, default=None, help="Limita i video per test rapidi")
    parser.add_argument("--no-pretrained", action="store_true", help="Inizializza senza download")
    parser.add_argument("--dry-run", action="store_true", help="Test rapido con batch sintetici")
    parser.add_argument("--output", type=Path, default=None, help="Percorso checkpoint .pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    spec = get_model_spec(args.model)
    img_size = args.img_size or spec.img_size
    out_path = args.output or _default_output_path(args.model, args.dry_run)

    print(f"Device: {device} | AMP: {use_amp} | Modello: {args.model} | Input: {config.CLIP_LEN}x{img_size}x{img_size}")
    train_loader, val_loader = _load_dataloaders(
        args, img_size=img_size, mean=spec.mean, std=spec.std
    )

    is_dual_fusion = args.model == "dual_s3d_r2p1d"
    model = build_action_model(
        name=args.model,
        pretrained=(not args.no_pretrained) and (not is_dual_fusion),
        num_classes=args.num_classes,
        dropout=args.dropout,
        fusion_dim=args.fusion_dim,
        branch_dropout=args.branch_dropout,
        init_s3d_weight=args.init_s3d_weight,
    ).to(device)
    if is_dual_fusion and not args.dry_run and not args.no_pretrained:
        assert isinstance(model, DualS3DR2Plus1DFusion)
        print(f"Carico backbone v2 per fusione: S3D={args.s3d_weights} | R(2+1)D={args.r2p1d_weights}")
        load_dual_fusion_backbones(model, args.s3d_weights, args.r2p1d_weights, device=device)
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
            out_path,
            model,
            model_name=args.model,
            num_classes=args.num_classes,
            dropout=args.dropout,
            config_dict=cfg_snapshot,
            extra={"val_metrics": metrics, "dry_run": args.dry_run},
        )

    best_metrics: dict[str, float] = {}

    # Stadio A: warm-up della sola testa finale (o unica fase per dual_fusion con backbone congelati)
    if args.epochs_head > 0:
        set_trainable_stage(model, args.model, "head")
        trainable, total = count_parameters(model)
        print(f"\n--- Stadio A (head warm-up / fusion) | params addestrabili: {trainable:,}/{total:,} ---")
        opt_head = torch.optim.AdamW(
            get_optimizer_param_groups(model, args.model, 0.0, args.head_lr, args.weight_decay)
        )
        head_only = args.epochs_ft <= 0
        sched_head = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt_head, T_max=args.epochs_head, eta_min=1e-6)
            if head_only
            else None
        )
        _, best_metrics = _run_stage(
            "StageA",
            model,
            train_loader,
            val_loader,
            criterion,
            opt_head,
            scheduler=sched_head,
            epochs=args.epochs_head,
            device=device,
            use_amp=use_amp,
            patience=args.patience if head_only else 0,
            label_smoothing=args.label_smoothing,
            eval_init=is_dual_fusion and (val_loader is not None),
            on_best=(_save_best if (val_loader is not None or head_only) else None),
            grad_accum=args.grad_accum,
        )

    # Stadio B: fine-tuning selettivo blocchi profondi + testa
    if args.epochs_ft > 0:
        set_trainable_stage(
            model, args.model, "partial", unfreeze_blocks=args.unfreeze_blocks
        )
        trainable, total = count_parameters(model)
        print(
            f"\n--- Stadio B (fine-tuning selettivo, LLRD={args.llrd}, warmup={args.warmup_epochs}) "
            f"| params addestrabili: {trainable:,}/{total:,} ---"
        )
        opt_ft = torch.optim.AdamW(
            get_optimizer_param_groups(
                model,
                args.model,
                args.backbone_lr,
                args.ft_head_lr,
                args.weight_decay,
                layer_decay=args.llrd,
            )
        )
        scheduler = build_stage_b_scheduler(
            opt_ft, args.epochs_ft, warmup_epochs=args.warmup_epochs
        )
        _, best_metrics = _run_stage(
            "StageB",
            model,
            train_loader,
            val_loader,
            criterion,
            opt_ft,
            scheduler=scheduler,
            epochs=args.epochs_ft,
            device=device,
            use_amp=use_amp,
            patience=args.patience,
            label_smoothing=args.label_smoothing,
            eval_init=is_dual_fusion and args.epochs_head <= 0,
            on_best=_save_best,
            mixup_alpha=args.mixup_alpha,
            ema_decay=args.ema_decay,
            grad_accum=args.grad_accum,
        )

    saved = save_checkpoint(
        out_path,
        model,
        model_name=args.model,
        num_classes=args.num_classes,
        dropout=args.dropout,
        config_dict=cfg_snapshot,
        extra={"val_metrics": best_metrics, "dry_run": args.dry_run},
    )
    print(f"\nCheckpoint salvato in: {saved}")


if __name__ == "__main__":
    main()
