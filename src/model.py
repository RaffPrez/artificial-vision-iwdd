"""Factory modelli di Action Recognition, fine-tuning a 2 stadi e checkpoint offline.

Supporta: r2plus1d_18, s3d, mc3_18, r3d_18, mvit_v2_s (torchvision.models.video).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from torchvision.models import video as tv_video


KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)
MVIT_MEAN = (0.45, 0.45, 0.45)
MVIT_STD = (0.225, 0.225, 0.225)


@dataclass(frozen=True)
class ModelSpec:
    """Metadati e costruttore per ciascuna architettura video supportata."""

    builder: Callable[..., nn.Module]
    weights: Any
    head_attr: str
    img_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    family: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "r2plus1d_18": ModelSpec(
        builder=tv_video.r2plus1d_18,
        weights=tv_video.R2Plus1D_18_Weights.KINETICS400_V1,
        head_attr="fc",
        img_size=112,
        mean=KINETICS_MEAN,
        std=KINETICS_STD,
        family="video_resnet",
    ),
    "mc3_18": ModelSpec(
        builder=tv_video.mc3_18,
        weights=tv_video.MC3_18_Weights.KINETICS400_V1,
        head_attr="fc",
        img_size=112,
        mean=KINETICS_MEAN,
        std=KINETICS_STD,
        family="video_resnet",
    ),
    "r3d_18": ModelSpec(
        builder=tv_video.r3d_18,
        weights=tv_video.R3D_18_Weights.KINETICS400_V1,
        head_attr="fc",
        img_size=112,
        mean=KINETICS_MEAN,
        std=KINETICS_STD,
        family="video_resnet",
    ),
    "s3d": ModelSpec(
        builder=tv_video.s3d,
        weights=tv_video.S3D_Weights.KINETICS400_V1,
        head_attr="classifier",
        img_size=224,
        mean=KINETICS_MEAN,
        std=KINETICS_STD,
        family="s3d",
    ),
    "mvit_v2_s": ModelSpec(
        builder=tv_video.mvit_v2_s,
        weights=tv_video.MViT_V2_S_Weights.KINETICS400_V1,
        head_attr="head",
        img_size=224,
        mean=MVIT_MEAN,
        std=MVIT_STD,
        family="mvit",
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    """Restituisce le specifiche di default (input size, mean, std) per il modello."""
    if name not in MODEL_REGISTRY:
        supported = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Modello '{name}' non supportato. Disponibili: {supported}")
    return MODEL_REGISTRY[name]


def _replace_head(model: nn.Module, spec: ModelSpec, num_classes: int, dropout: float) -> None:
    """Sostituisce la testa di classificazione mantenendo compatibilita' col forward."""
    if spec.family == "video_resnet":
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif spec.family == "s3d":
        # S3D.forward() applica self.classifier(x) su tensori 5D prima di torch.mean
        conv = model.classifier[1]
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Conv3d(conv.in_channels, num_classes, kernel_size=1, stride=1, bias=True),
        )
    elif spec.family == "mvit":
        in_features = model.head[-1].in_features
        model.head = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Famiglia modello non gestita: {spec.family}")


def build_action_model(
    name: str = "r2plus1d_18",
    pretrained: bool = True,
    num_classes: int = 1,
    dropout: float = 0.3,
) -> nn.Module:
    """Costruisce il modello di Action Recognition con testa Dropout + Linear/Conv3d.

    Con ``pretrained=False`` passa ``weights=None`` (nessun download a runtime).
    Output: logits grezzi di shape ``(B, num_classes)``.
    """
    spec = get_model_spec(name)
    weights = spec.weights if pretrained else None
    model = spec.builder(weights=weights)
    _replace_head(model, spec, num_classes=num_classes, dropout=dropout)
    return model


def _set_module_grad(module: nn.Module, requires_grad: bool) -> None:
    """Imposta requires_grad su tutti i parametri di un sottomodulo."""
    for param in module.parameters():
        param.requires_grad = requires_grad


def set_trainable_stage(model: nn.Module, model_name: str, stage: str) -> None:
    """Configura quali blocchi sono addestrabili per il fine-tuning graduale.

    - ``"head"`` (Stadio A): congela tutto il backbone, allena solo la testa finale.
    - ``"partial"`` (Stadio B): sblocca solo i blocchi profondi + testa per ridurre
      l'overfitting sugli sfondi OOD.
    - ``"all"``: sblocca l'intera rete.
    """
    spec = get_model_spec(model_name)
    if stage == "all":
        _set_module_grad(model, True)
        return

    if stage not in ("head", "partial"):
        raise ValueError(f"Stage '{stage}' non valido. Usa 'head', 'partial' o 'all'.")

    _set_module_grad(model, False)
    _set_module_grad(getattr(model, spec.head_attr), True)

    if stage == "head":
        return

    if spec.family == "video_resnet":
        # Congela stem, layer1, layer2; sblocca layer3 + layer4 (+ fc gia' sbloccata)
        _set_module_grad(model.layer3, True)
        _set_module_grad(model.layer4, True)
    elif spec.family == "s3d":
        n_blocks = len(model.features)
        for block in model.features[n_blocks // 2 :]:
            _set_module_grad(block, True)
    elif spec.family == "mvit":
        n_blocks = len(model.blocks)
        for block in model.blocks[n_blocks // 2 :]:
            _set_module_grad(block, True)
        if hasattr(model, "norm"):
            _set_module_grad(model.norm, True)


def get_optimizer_param_groups(
    model: nn.Module,
    model_name: str,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Costruisce i param_groups per AdamW con LR differenziato backbone/testa."""
    spec = get_model_spec(model_name)
    head_prefix = f"{spec.head_attr}."

    buckets: dict[tuple[float, float], list[nn.Parameter]] = {
        (backbone_lr, weight_decay): [],
        (backbone_lr, 0.0): [],
        (head_lr, weight_decay): [],
        (head_lr, 0.0): [],
    }
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = head_lr if param_name.startswith(head_prefix) else backbone_lr
        # Bias e parametri di normalizzazione (1D) senza weight decay
        wd = 0.0 if (param.ndim <= 1 or param_name.endswith(".bias")) else weight_decay
        buckets[(lr, wd)].append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in buckets.items()
        if params
    ]


def _sanitize_for_checkpoint(obj: Any) -> Any:
    """Converte Path in stringhe per mantenere il checkpoint portabile tra OS."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_checkpoint(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_checkpoint(v) for v in obj]
    return obj


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    model_name: str,
    num_classes: int = 1,
    dropout: float = 0.3,
    config_dict: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Salva un checkpoint autonomo (state_dict + config) caricabile offline."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    spec = get_model_spec(model_name)
    payload: dict[str, Any] = {
        "model_name": model_name,
        "num_classes": num_classes,
        "dropout": dropout,
        "img_size": spec.img_size,
        "mean": list(spec.mean),
        "std": list(spec.std),
        "config": _sanitize_for_checkpoint(config_dict or {}),
        "state_dict": model.state_dict(),
    }
    if extra:
        payload["extra"] = _sanitize_for_checkpoint(extra)
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Carica un checkpoint locale costruendo il modello con weights=None (offline)."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    num_classes = int(ckpt.get("num_classes", 1))
    dropout = float(ckpt.get("dropout", 0.3))

    model = build_action_model(
        name=model_name,
        pretrained=False,
        num_classes=num_classes,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Restituisce (parametri_addestrabili, parametri_totali)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
