"""Factory modelli di Action Recognition, fine-tuning a 2 stadi e checkpoint offline.

Supporta: r2plus1d_18, s3d, mc3_18, r3d_18, mvit_v2_s, swin3d_t, swin3d_s, swin3d_b,
dual_s3d_r2p1d, videomae_large_k400, videomae_base_ssv2, vjepa2_vitl_ssv2, timesformer_hr_ssv2,
dinov2_base_temporal, siglip_base_temporal.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import video as tv_video


KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)
MVIT_MEAN = (0.45, 0.45, 0.45)
MVIT_STD = (0.225, 0.225, 0.225)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)
SWIN3D_MEAN = IMAGENET_MEAN
SWIN3D_STD = IMAGENET_STD


@dataclass(frozen=True)
class ModelSpec:
    """Metadati e costruttore per ciascuna architettura video supportata."""

    builder: Callable[..., nn.Module] | None
    weights: Any
    head_attr: str
    img_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    family: str
    hf_repo: str | None = None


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
    "swin3d_t": ModelSpec(
        builder=tv_video.swin3d_t,
        weights=tv_video.Swin3D_T_Weights.KINETICS400_V1,
        head_attr="head",
        img_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        family="swin3d",
    ),
    "swin3d_s": ModelSpec(
        builder=tv_video.swin3d_s,
        weights=tv_video.Swin3D_S_Weights.KINETICS400_V1,
        head_attr="head",
        img_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        family="swin3d",
    ),
    "swin3d_b": ModelSpec(
        builder=tv_video.swin3d_b,
        weights=tv_video.Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1,
        head_attr="head",
        img_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        family="swin3d",
    ),
    "dual_s3d_r2p1d": ModelSpec(
        builder=None,  # costruito tramite DualS3DR2Plus1DFusion
        weights=None,
        head_attr="fusion",
        img_size=224,
        mean=KINETICS_MEAN,
        std=KINETICS_STD,
        family="dual_fusion",
    ),
    "videomae_large_k400": ModelSpec(
        builder=None,
        weights=None,
        head_attr="head",
        img_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        family="videomae",
        hf_repo="MCG-NJU/videomae-large-finetuned-kinetics",
    ),
    "videomae_base_ssv2": ModelSpec(
        builder=None,
        weights=None,
        head_attr="head",
        img_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        family="videomae",
        hf_repo="MCG-NJU/videomae-base-finetuned-ssv2",
    ),
    "vjepa2_vitl_ssv2": ModelSpec(
        builder=None,
        weights=None,
        head_attr="head",
        img_size=256,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        family="vjepa2",
        hf_repo="facebook/vjepa2-vitl-fpc16-256-ssv2",
    ),
    "timesformer_hr_ssv2": ModelSpec(
        builder=None,
        weights=None,
        head_attr="head",
        img_size=448,
        mean=MVIT_MEAN,
        std=MVIT_STD,
        family="timesformer",
        hf_repo="facebook/timesformer-hr-finetuned-ssv2",
    ),
    "dinov2_base_temporal": ModelSpec(
        builder=None,
        weights=None,
        head_attr="head",
        img_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        family="dinov2_temporal",
        hf_repo="facebook/dinov2-base",
    ),
    "siglip_base_temporal": ModelSpec(
        builder=None,
        weights=None,
        head_attr="head",
        img_size=224,
        mean=SIGLIP_MEAN,
        std=SIGLIP_STD,
        family="siglip_temporal",
        hf_repo="google/siglip-base-patch16-224",
    ),
}


def _freeze_eval_if_no_grad(module: nn.Module) -> None:
    """Mantiene in eval() (proteggendo le BatchNorm) un modulo completamente congelato."""
    if not any(p.requires_grad for p in module.parameters()):
        module.eval()


class DualFusionHead(nn.Module):
    """Testa adattiva (Gated Residual Feature Fusion) per unire S3D@224 e R(2+1)D@112."""

    def __init__(
        self,
        s3d_dim: int = 1024,
        r2p1d_dim: int = 512,
        fusion_dim: int = 128,
        num_classes: int = 1,
        dropout: float = 0.5,
        branch_dropout: float = 0.2,
        init_s3d_weight: float = 0.6,
    ) -> None:
        super().__init__()
        self.fusion_dim = int(fusion_dim)
        self.branch_dropout = float(branch_dropout)

        self.proj_s3d = nn.Sequential(
            nn.LayerNorm(s3d_dim),
            nn.Dropout(p=dropout),
            nn.Linear(s3d_dim, self.fusion_dim),
            nn.GELU(),
        )
        self.proj_r2p = nn.Sequential(
            nn.LayerNorm(r2p1d_dim),
            nn.Dropout(p=dropout),
            nn.Linear(r2p1d_dim, self.fusion_dim),
            nn.GELU(),
        )
        self.branch_gate = nn.Sequential(
            nn.LayerNorm(self.fusion_dim * 2),
            nn.Dropout(p=dropout),
            nn.Linear(self.fusion_dim * 2, 1),
        )
        self.feature_gate = nn.Linear(self.fusion_dim * 2, self.fusion_dim)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(self.fusion_dim),
            nn.Dropout(p=dropout),
            nn.Linear(self.fusion_dim, num_classes),
        )
        self._init_residual_start(init_s3d_weight)

    def _init_residual_start(self, init_s3d_weight: float) -> None:
        """Parte esattamente dal bilanciamento residuo (es. 0.6 S3D + 0.4 R(2+1)D) con delta=0."""
        w = min(max(float(init_s3d_weight), 0.05), 0.95)
        gate_linear = self.branch_gate[-1]
        assert isinstance(gate_linear, nn.Linear)
        nn.init.zeros_(gate_linear.weight)
        nn.init.constant_(gate_linear.bias, math.log(w / (1.0 - w)))

        delta_linear = self.delta_head[-1]
        assert isinstance(delta_linear, nn.Linear)
        nn.init.zeros_(delta_linear.weight)
        nn.init.zeros_(delta_linear.bias)

    def forward(
        self,
        f_s3d: torch.Tensor,
        logit_s3d: torch.Tensor,
        f_r2p: torch.Tensor,
        logit_r2p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u_s3d = self.proj_s3d(f_s3d)
        u_r2p = self.proj_r2p(f_r2p)

        keep_s3d: torch.Tensor | None = None
        keep_r2p: torch.Tensor | None = None
        if self.training and self.branch_dropout > 0.0:
            bsz = u_s3d.size(0)
            rand = torch.rand(bsz, 1, device=u_s3d.device)
            half_p = 0.5 * self.branch_dropout
            drop_s3d = (rand < half_p).to(u_s3d.dtype)
            drop_r2p = ((rand >= half_p) & (rand < self.branch_dropout)).to(u_s3d.dtype)
            keep_s3d = 1.0 - drop_s3d
            keep_r2p = 1.0 - drop_r2p
            u_s3d = u_s3d * keep_s3d
            u_r2p = u_r2p * keep_r2p

        joint = torch.cat([u_s3d, u_r2p], dim=1)
        alpha = torch.sigmoid(self.branch_gate(joint))
        feat_g = torch.sigmoid(self.feature_gate(joint))

        if keep_s3d is not None and keep_r2p is not None:
            alpha = torch.where(keep_s3d == 0.0, torch.zeros_like(alpha), alpha)
            alpha = torch.where(keep_r2p == 0.0, torch.ones_like(alpha), alpha)
            feat_g = torch.where(keep_s3d == 0.0, torch.zeros_like(feat_g), feat_g)
            feat_g = torch.where(keep_r2p == 0.0, torch.ones_like(feat_g), feat_g)

        base_logit = alpha * logit_s3d + (1.0 - alpha) * logit_r2p
        fused = feat_g * u_s3d + (1.0 - feat_g) * u_r2p
        delta_logit = self.delta_head(fused)
        return base_logit + delta_logit, alpha


class DualS3DR2Plus1DFusion(nn.Module):
    """Modello unico Multi-Scale Dual-Backbone: S3D (224x224) + R(2+1)D-18 (112x112)."""

    def __init__(
        self,
        pretrained: bool = False,
        num_classes: int = 1,
        dropout: float = 0.5,
        backbone_dropout: float = 0.3,
        fusion_dim: int = 128,
        branch_dropout: float = 0.2,
        init_s3d_weight: float = 0.6,
        r2p1d_size: int = 112,
    ) -> None:
        super().__init__()
        self.r2p1d_size = int(r2p1d_size)
        self.fusion_dim = int(fusion_dim)
        self.branch_dropout = float(branch_dropout)

        self.s3d = build_action_model(
            name="s3d",
            pretrained=pretrained,
            num_classes=num_classes,
            dropout=backbone_dropout,
        )
        self.r2p1d = build_action_model(
            name="r2plus1d_18",
            pretrained=pretrained,
            num_classes=num_classes,
            dropout=backbone_dropout,
        )

        s3d_dim = int(self.s3d.classifier[1].in_channels)
        r2p1d_dim = int(self.r2p1d.fc[1].in_features)
        self.fusion = DualFusionHead(
            s3d_dim=s3d_dim,
            r2p1d_dim=r2p1d_dim,
            fusion_dim=fusion_dim,
            num_classes=num_classes,
            dropout=dropout,
            branch_dropout=branch_dropout,
            init_s3d_weight=init_s3d_weight,
        )
        self.last_alpha: torch.Tensor | None = None

    def train(self, mode: bool = True) -> "DualS3DR2Plus1DFusion":
        """Mantiene in eval() i blocchi backbone congelati per non alterarne le BatchNorm."""
        super().train(mode)
        if mode:
            _freeze_eval_if_no_grad(self.s3d)
            for block in self.s3d.features:
                _freeze_eval_if_no_grad(block)
            _freeze_eval_if_no_grad(self.r2p1d)
            for name in ("stem", "layer1", "layer2", "layer3", "layer4"):
                _freeze_eval_if_no_grad(getattr(self.r2p1d, name))
        return self

    def _downsample_for_r2p1d(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if h == self.r2p1d_size and w == self.r2p1d_size:
            return x
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x_small = F.interpolate(
            x_2d,
            size=(self.r2p1d_size, self.r2p1d_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        return x_small.reshape(b, t, c, self.r2p1d_size, self.r2p1d_size).permute(0, 2, 1, 3, 4).contiguous()

    def _forward_s3d(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_map = self.s3d.avgpool(self.s3d.features(x))
        f_s3d = feat_map.mean(dim=(2, 3, 4))
        logit_s3d = self.s3d.classifier(feat_map).mean(dim=(2, 3, 4))
        return f_s3d, logit_s3d

    def _forward_r2p1d(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_small = self._downsample_for_r2p1d(x)
        h = self.r2p1d.stem(x_small)
        h = self.r2p1d.layer1(h)
        h = self.r2p1d.layer2(h)
        h = self.r2p1d.layer3(h)
        h = self.r2p1d.layer4(h)
        f_r2p = self.r2p1d.avgpool(h).flatten(1)
        logit_r2p = self.r2p1d.fc(f_r2p)
        return f_r2p, logit_r2p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s3d_grad = torch.is_grad_enabled() and (
            x.requires_grad or any(p.requires_grad for p in self.s3d.parameters())
        )
        with torch.set_grad_enabled(s3d_grad):
            f_s3d, logit_s3d = self._forward_s3d(x)

        r2p_grad = torch.is_grad_enabled() and (
            x.requires_grad or any(p.requires_grad for p in self.r2p1d.parameters())
        )
        with torch.set_grad_enabled(r2p_grad):
            f_r2p, logit_r2p = self._forward_r2p1d(x)

        logit, alpha = self.fusion(f_s3d, logit_s3d, f_r2p, logit_r2p)
        self.last_alpha = alpha.detach()
        return logit


def load_dual_fusion_backbones(
    model: DualS3DR2Plus1DFusion,
    s3d_checkpoint: str | Path,
    r2p1d_checkpoint: str | Path,
    device: str | torch.device = "cpu",
) -> None:
    """Inizializza i due rami di DualS3DR2Plus1DFusion dai checkpoint v2 gia' addestrati."""
    s3d_ckpt = torch.load(Path(s3d_checkpoint), map_location=device, weights_only=False)
    r2p_ckpt = torch.load(Path(r2p1d_checkpoint), map_location=device, weights_only=False)

    if s3d_ckpt.get("model_name") != "s3d":
        raise ValueError(
            f"--s3d-weights deve essere un checkpoint 's3d', trovato '{s3d_ckpt.get('model_name')}' in {s3d_checkpoint}"
        )
    if r2p_ckpt.get("model_name") != "r2plus1d_18":
        raise ValueError(
            f"--r2p1d-weights deve essere un checkpoint 'r2plus1d_18', trovato '{r2p_ckpt.get('model_name')}' in {r2p1d_checkpoint}"
        )

    model.s3d.load_state_dict(s3d_ckpt["state_dict"])
    model.r2p1d.load_state_dict(r2p_ckpt["state_dict"])


def _default_videomae_config_dict(model_name: str) -> dict[str, Any]:
    """Configurazione di fallback offline per VideoMAE Base/Large (16x224x224)."""
    is_base = "base" in model_name.lower()
    return {
        "image_size": 224,
        "patch_size": 16,
        "num_channels": 3,
        "num_frames": 16,
        "tubelet_size": 2,
        "hidden_size": 768 if is_base else 1024,
        "num_hidden_layers": 12 if is_base else 24,
        "num_attention_heads": 12 if is_base else 16,
        "intermediate_size": 3072 if is_base else 4096,
        "use_mean_pooling": True,
    }


def _set_hf_grad_checkpointing(module: nn.Module | None, enabled: bool) -> None:
    """Abilita/disabilita gradient checkpointing non-reentrant su encoder HF (safe con blocchi congelati)."""
    if module is None:
        return
    if enabled and hasattr(module, "gradient_checkpointing_enable"):
        try:
            module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            try:
                module.gradient_checkpointing_enable()
            except ValueError:
                pass
        except ValueError:
            pass
    elif (not enabled) and hasattr(module, "gradient_checkpointing_disable"):
        module.gradient_checkpointing_disable()


def _set_videomae_grad_checkpointing(model: nn.Module, enabled: bool) -> None:
    """Abilita/disabilita gradient checkpointing non-reentrant su VideoMAE (safe con blocchi parzialmente congelati)."""
    _set_hf_grad_checkpointing(getattr(model, "videomae", None), enabled)


def _set_vjepa2_grad_checkpointing(model: nn.Module, enabled: bool) -> None:
    """Abilita/disabilita gradient checkpointing non-reentrant su V-JEPA 2."""
    _set_hf_grad_checkpointing(getattr(model, "vjepa2", None), enabled)


def _set_timesformer_grad_checkpointing(model: nn.Module, enabled: bool) -> None:
    """Abilita/disabilita gradient checkpointing non-reentrant su TimeSformer."""
    _set_hf_grad_checkpointing(getattr(model, "timesformer", None), enabled)


def _set_vision_grad_checkpointing(model: nn.Module, enabled: bool) -> None:
    """Abilita/disabilita gradient checkpointing non-reentrant su backbone immagine (DINOv2/SigLIP)."""
    _set_hf_grad_checkpointing(getattr(model, "vision", None), enabled)


def _default_dinov2_config_dict() -> dict[str, Any]:
    """Configurazione di fallback offline per DINOv2-Base (224x224, patch 14)."""
    return {
        "image_size": 224,
        "patch_size": 14,
        "num_channels": 3,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
    }


def _default_siglip_config_dict() -> dict[str, Any]:
    """Configurazione di fallback offline per SigLIP-Base (224x224, patch 16)."""
    return {
        "image_size": 224,
        "patch_size": 16,
        "num_channels": 3,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
    }


def _vision_encoder_layers(vision: nn.Module) -> nn.ModuleList:
    """Restituisce i layer dell'encoder per Dinov2Model o SiglipVisionModel."""
    encoder = getattr(vision, "encoder", None)
    if encoder is not None:
        layers = getattr(encoder, "layer", None)
        if layers is None:
            layers = getattr(encoder, "layers", None)
        if layers is not None:
            return layers
    vm = getattr(vision, "vision_model", None)
    vm_enc = getattr(vm, "encoder", None)
    if vm_enc is not None:
        layers = getattr(vm_enc, "layers", None)
        if layers is None:
            layers = getattr(vm_enc, "layer", None)
        if layers is not None:
            return layers
    return nn.ModuleList()


def _vision_post_modules(vision: nn.Module) -> list[nn.Module]:
    """Restituisce layernorm/head finali di Dinov2Model o SiglipVisionModel."""
    mods: list[nn.Module] = []
    ln = getattr(vision, "layernorm", None)
    if ln is not None:
        mods.append(ln)
    vm = getattr(vision, "vision_model", None)
    if vm is not None:
        for attr in ("post_layernorm", "head"):
            m = getattr(vm, attr, None)
            if m is not None:
                mods.append(m)
    return mods


def _default_timesformer_config_dict(model_name: str) -> dict[str, Any]:
    """Configurazione di fallback offline per TimeSformer-HR SSv2 (16x448x448)."""
    _ = model_name
    return {
        "image_size": 448,
        "patch_size": 16,
        "num_channels": 3,
        "num_frames": 16,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "attention_type": "divided_space_time",
    }


def _default_vjepa2_config_dict(model_name: str) -> dict[str, Any]:
    """Configurazione di fallback offline per V-JEPA 2 ViT-Large (16x256x256)."""
    _ = model_name
    return {
        "model_type": "vjepa2",
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "crop_size": 256,
        "frames_per_clip": 16,
        "num_labels": 1,
    }


def _vjepa2_encoder_layers(model: nn.Module) -> nn.ModuleList:
    """Restituisce i layer dell'encoder V-JEPA 2 gestendo varianti `.layer` / `.layers`."""
    encoder = getattr(getattr(model, "vjepa2", None), "encoder", None)
    layers = getattr(encoder, "layer", None)
    if layers is None:
        layers = getattr(encoder, "layers", None)
    return layers if layers is not None else nn.ModuleList()


def _vjepa2_encoder_layernorm(model: nn.Module) -> nn.Module | None:
    """Restituisce la layernorm finale dell'encoder V-JEPA 2 se presente."""
    vjepa2 = getattr(model, "vjepa2", None)
    encoder = getattr(vjepa2, "encoder", None)
    ln = getattr(encoder, "layernorm", None)
    if ln is None:
        ln = getattr(vjepa2, "layernorm", None)
    return ln


class VideoMAEActionModel(nn.Module):
    """Wrapper per VideoMAE (HuggingFace) compatibile con la pipeline 5D (B, 3, T, H, W) e checkpoint offline."""

    def __init__(
        self,
        model_name: str,
        hf_repo: str | None,
        pretrained: bool = True,
        num_classes: int = 1,
        dropout: float = 0.3,
        hf_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        try:
            from transformers import VideoMAEConfig, VideoMAEForVideoClassification, VideoMAEModel
        except ImportError as exc:
            raise ImportError(
                "Pacchetto `transformers` mancante. Installalo con: pip install transformers"
            ) from exc

        self.model_name = model_name
        self.hf_repo = hf_repo

        if pretrained:
            if not hf_repo:
                raise ValueError(f"hf_repo mancante per il modello pretrained '{model_name}'.")
            hf_cls = VideoMAEForVideoClassification.from_pretrained(hf_repo)
            self.videomae = hf_cls.videomae
            fc_norm = getattr(hf_cls, "fc_norm", None)
            self.fc_norm: nn.Module = fc_norm if fc_norm is not None else nn.Identity()
        else:
            cfg_dict = dict(hf_config) if hf_config is not None else _default_videomae_config_dict(model_name)
            cfg = VideoMAEConfig.from_dict(cfg_dict)
            self.videomae = VideoMAEModel(cfg)
            eps = float(getattr(cfg, "layer_norm_eps", 1e-12))
            self.fc_norm = (
                nn.LayerNorm(cfg.hidden_size, eps=eps)
                if getattr(cfg, "use_mean_pooling", True)
                else nn.Identity()
            )

        self.hidden_size = int(self.videomae.config.hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.hidden_size, num_classes),
        )

    def train(self, mode: bool = True) -> "VideoMAEActionModel":
        """Mantiene in eval() embeddings e blocchi encoder congelati."""
        super().train(mode)
        if mode:
            _freeze_eval_if_no_grad(self.videomae)
            if hasattr(self.videomae, "embeddings"):
                _freeze_eval_if_no_grad(self.videomae.embeddings)
            encoder = getattr(self.videomae, "encoder", None)
            layers = getattr(encoder, "layer", None)
            if layers is not None:
                for block in layers:
                    _freeze_eval_if_no_grad(block)
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Estrae il vettore di feature (B, hidden_size) da tensore (B, 3, T, H, W)."""
        pixel_values = x.permute(0, 2, 1, 3, 4).contiguous()
        enc_grad = torch.is_grad_enabled() and (
            x.requires_grad or any(p.requires_grad for p in self.videomae.parameters())
        )
        with torch.set_grad_enabled(enc_grad):
            outputs = self.videomae(pixel_values=pixel_values)
        seq = outputs.last_hidden_state
        pooled = seq.mean(dim=1)
        return self.fc_norm(pooled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


class VJEPA2ActionModel(nn.Module):
    """Wrapper per V-JEPA 2 (HuggingFace) compatibile con pipeline 5D (B, 3, T, H, W) e checkpoint offline."""

    def __init__(
        self,
        model_name: str,
        hf_repo: str | None,
        pretrained: bool = True,
        num_classes: int = 1,
        dropout: float = 0.3,
        hf_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        try:
            from transformers import VJEPA2Config, VJEPA2ForVideoClassification
        except ImportError as exc:
            raise ImportError(
                "Pacchetto `transformers` aggiornato (>=4.53) richiesto per V-JEPA 2. "
                "Installalo con: pip install -U transformers"
            ) from exc

        self.model_name = model_name
        self.hf_repo = hf_repo

        if pretrained:
            if not hf_repo:
                raise ValueError(f"hf_repo mancante per il modello pretrained '{model_name}'.")
            hf_cls = VJEPA2ForVideoClassification.from_pretrained(hf_repo)
        else:
            cfg_dict = dict(hf_config) if hf_config is not None else _default_vjepa2_config_dict(model_name)
            cfg = VJEPA2Config.from_dict(cfg_dict)
            hf_cls = VJEPA2ForVideoClassification(cfg)

        self.vjepa2 = hf_cls.vjepa2
        self.pooler = hf_cls.pooler

        params = inspect.signature(self.vjepa2.forward).parameters
        self._use_videos_kwarg = "pixel_values_videos" in params
        self._supports_skip_predictor = "skip_predictor" in params

        self.hidden_size = int(self.vjepa2.config.hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.hidden_size, num_classes),
        )

    def train(self, mode: bool = True) -> "VJEPA2ActionModel":
        """Mantiene in eval() encoder, embeddings, pooler e blocchi congelati."""
        super().train(mode)
        if mode:
            _freeze_eval_if_no_grad(self.vjepa2)
            _freeze_eval_if_no_grad(self.pooler)
            emb = getattr(self.vjepa2, "embeddings", None)
            if emb is not None:
                _freeze_eval_if_no_grad(emb)
            encoder = getattr(self.vjepa2, "encoder", None)
            enc_emb = getattr(encoder, "embeddings", None)
            if enc_emb is not None:
                _freeze_eval_if_no_grad(enc_emb)
            for block in _vjepa2_encoder_layers(self):
                _freeze_eval_if_no_grad(block)
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Estrae il vettore di feature (B, hidden_size) da tensore (B, 3, T, H, W)."""
        pixel_values = x.permute(0, 2, 1, 3, 4).contiguous()
        enc_grad = torch.is_grad_enabled() and (
            x.requires_grad or any(p.requires_grad for p in self.vjepa2.parameters())
        )
        kwargs: dict[str, Any] = {}
        if self._use_videos_kwarg:
            kwargs["pixel_values_videos"] = pixel_values
        else:
            kwargs["pixel_values"] = pixel_values
        if self._supports_skip_predictor:
            kwargs["skip_predictor"] = True
        with torch.set_grad_enabled(enc_grad):
            outputs = self.vjepa2(**kwargs)
        seq = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]

        pooler_grad = torch.is_grad_enabled() and (
            enc_grad or any(p.requires_grad for p in self.pooler.parameters())
        )
        with torch.set_grad_enabled(pooler_grad):
            pooled = self.pooler(seq)
        if pooled.ndim == 3:
            pooled = pooled.squeeze(1) if pooled.size(1) == 1 else pooled.mean(dim=1)
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


class TimesformerActionModel(nn.Module):
    """Wrapper per TimeSformer (HuggingFace) compatibile con pipeline 5D (B, 3, T, H, W) e checkpoint offline."""

    def __init__(
        self,
        model_name: str,
        hf_repo: str | None,
        pretrained: bool = True,
        num_classes: int = 1,
        dropout: float = 0.3,
        hf_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        try:
            from transformers import (
                TimesformerConfig,
                TimesformerForVideoClassification,
                TimesformerModel,
            )
        except ImportError as exc:
            raise ImportError(
                "Pacchetto `transformers` mancante. Installalo con: pip install transformers"
            ) from exc

        self.model_name = model_name
        self.hf_repo = hf_repo

        if pretrained:
            if not hf_repo:
                raise ValueError(f"hf_repo mancante per il modello pretrained '{model_name}'.")
            hf_cls = TimesformerForVideoClassification.from_pretrained(hf_repo)
            self.timesformer = hf_cls.timesformer
        else:
            cfg_dict = (
                dict(hf_config)
                if hf_config is not None
                else _default_timesformer_config_dict(model_name)
            )
            cfg = TimesformerConfig.from_dict(cfg_dict)
            self.timesformer = TimesformerModel(cfg)

        self.hidden_size = int(self.timesformer.config.hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.hidden_size, num_classes),
        )

    def train(self, mode: bool = True) -> "TimesformerActionModel":
        """Mantiene in eval() embeddings e blocchi encoder congelati."""
        super().train(mode)
        if mode:
            _freeze_eval_if_no_grad(self.timesformer)
            if hasattr(self.timesformer, "embeddings"):
                _freeze_eval_if_no_grad(self.timesformer.embeddings)
            encoder = getattr(self.timesformer, "encoder", None)
            layers = getattr(encoder, "layer", None)
            if layers is not None:
                for block in layers:
                    _freeze_eval_if_no_grad(block)
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Estrae il token [CLS] (B, hidden_size) da tensore (B, 3, T, H, W)."""
        pixel_values = x.permute(0, 2, 1, 3, 4).contiguous()
        enc_grad = torch.is_grad_enabled() and (
            x.requires_grad or any(p.requires_grad for p in self.timesformer.parameters())
        )
        with torch.set_grad_enabled(enc_grad):
            outputs = self.timesformer(pixel_values=pixel_values)
        seq = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        return seq[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


class ImageBackboneTemporalActionModel(nn.Module):
    """Adattatore temporale + Semantic Patch Change su backbone immagine foundation (DINOv2 / SigLIP)."""

    def __init__(
        self,
        model_name: str,
        family: str,
        hf_repo: str | None,
        pretrained: bool = True,
        num_classes: int = 1,
        dropout: float = 0.3,
        hf_config: dict[str, Any] | None = None,
        temporal_dim: int = 256,
        frame_stride: int = 2,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.family = family
        self.hf_repo = hf_repo
        self.frame_stride = max(1, int(frame_stride))
        self.temporal_dim = int(temporal_dim)

        try:
            if family == "dinov2_temporal":
                from transformers import Dinov2Config, Dinov2Model

                if pretrained:
                    if not hf_repo:
                        raise ValueError(f"hf_repo mancante per '{model_name}'.")
                    self.vision = Dinov2Model.from_pretrained(hf_repo)
                else:
                    cfg_dict = dict(hf_config) if hf_config is not None else _default_dinov2_config_dict()
                    self.vision = Dinov2Model(Dinov2Config.from_dict(cfg_dict))
            elif family == "siglip_temporal":
                from transformers import SiglipVisionConfig, SiglipVisionModel

                if pretrained:
                    if not hf_repo:
                        raise ValueError(f"hf_repo mancante per '{model_name}'.")
                    self.vision = SiglipVisionModel.from_pretrained(hf_repo)
                else:
                    cfg_dict = dict(hf_config) if hf_config is not None else _default_siglip_config_dict()
                    self.vision = SiglipVisionModel(SiglipVisionConfig.from_dict(cfg_dict))
            else:
                raise ValueError(f"Famiglia vision temporale non supportata: {family!r}")
        except ImportError as exc:
            raise ImportError(
                "Pacchetto `transformers` mancante. Installalo con: pip install -U transformers"
            ) from exc

        self.hidden_size = int(self.vision.config.hidden_size)
        self.frame_proj = nn.Sequential(
            nn.Linear(2 * self.hidden_size + 2, self.temporal_dim),
            nn.LayerNorm(self.temporal_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, 32, self.temporal_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.temporal_dim,
            nhead=4,
            dim_feedforward=self.temporal_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.temporal_norm = nn.LayerNorm(self.temporal_dim)
        self.attn_pool = nn.Linear(self.temporal_dim, 1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.temporal_dim, num_classes),
        )

    def train(self, mode: bool = True) -> "ImageBackboneTemporalActionModel":
        """Mantiene in eval() backbone vision, embeddings e blocchi congelati."""
        super().train(mode)
        if mode:
            _freeze_eval_if_no_grad(self.vision)
            emb = getattr(self.vision, "embeddings", None)
            if emb is not None:
                _freeze_eval_if_no_grad(emb)
            vm = getattr(self.vision, "vision_model", None)
            if vm is not None:
                vm_emb = getattr(vm, "embeddings", None)
                if vm_emb is not None:
                    _freeze_eval_if_no_grad(vm_emb)
            for block in _vision_encoder_layers(self.vision):
                _freeze_eval_if_no_grad(block)
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Estrae feature temporali `(B, temporal_dim)` con Semantic Patch Change rispetto al frame 0."""
        x_sub = x[:, :, :: self.frame_stride, :, :]
        bsz, ch, t_sub, height, width = x_sub.shape
        px = x_sub.permute(0, 2, 1, 3, 4).reshape(bsz * t_sub, ch, height, width).contiguous()

        enc_grad = torch.is_grad_enabled() and (
            x.requires_grad or any(p.requires_grad for p in self.vision.parameters())
        )
        with torch.set_grad_enabled(enc_grad):
            out = self.vision(pixel_values=px)

        seq = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        if self.family == "dinov2_temporal":
            g_flat = seq[:, 0]
            p_flat = seq[:, 1:] if seq.size(1) > 1 else seq
        else:
            pooled = getattr(out, "pooler_output", None)
            g_flat = pooled if pooled is not None else seq.mean(dim=1)
            p_flat = seq

        g_tok = g_flat.reshape(bsz, t_sub, self.hidden_size)
        n_patches = p_flat.size(1)
        p_tok = p_flat.reshape(bsz, t_sub, n_patches, self.hidden_size)

        p_norm = F.normalize(p_tok.float(), dim=-1)
        diff0 = (1.0 - (p_norm * p_norm[:, :1]).sum(dim=-1)).clamp(0.0, 2.0)
        diff_mean = diff0.mean(dim=-1, keepdim=True).to(dtype=g_tok.dtype)
        k_top = min(8, n_patches)
        diff_top = diff0.topk(k_top, dim=-1).values.mean(dim=-1, keepdim=True).to(dtype=g_tok.dtype)

        delta_g = g_tok - g_tok[:, :1, :]
        fused = torch.cat([g_tok, delta_g, diff_mean, diff_top], dim=-1)
        h = self.frame_proj(fused) + self.pos_emb[:, :t_sub, :]
        h = self.temporal_norm(self.temporal_encoder(h))
        weights = torch.softmax(self.attn_pool(h), dim=1)
        return (h * weights).sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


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
    elif spec.family == "swin3d":
        in_features = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Famiglia modello non gestita: {spec.family}")


def get_feature_dim(model: nn.Module, model_name: str) -> int:
    """Restituisce la dimensione del vettore di feature prima della testa classificatrice."""
    spec = get_model_spec(model_name)
    if spec.family == "s3d":
        return int(model.classifier[1].in_channels)
    if spec.family == "video_resnet":
        return int(model.fc[1].in_features)
    if spec.family in ("mvit", "swin3d", "videomae", "vjepa2", "timesformer", "dinov2_temporal", "siglip_temporal"):
        return int(model.head[1].in_features)
    raise ValueError(f"Estrazione feature non supportata per la famiglia '{spec.family}'.")


def extract_features_and_logit(
    model: nn.Module, model_name: str, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estrae (feat, logit) con match numerico rispetto a model(x) in eval()."""
    spec = get_model_spec(model_name)
    if spec.family == "s3d":
        feat_map = model.avgpool(model.features(x))
        feat = feat_map.mean(dim=(2, 3, 4))
        logit = model.classifier(feat_map).mean(dim=(2, 3, 4))
        return feat, logit
    if spec.family == "video_resnet":
        h = model.layer4(model.layer3(model.layer2(model.layer1(model.stem(x)))))
        feat = model.avgpool(h).flatten(1)
        logit = model.fc(feat)
        return feat, logit
    if spec.family in ("mvit", "swin3d"):
        captured: list[torch.Tensor] = []

        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            captured.append(inputs[0])

        handle = model.head.register_forward_hook(_hook)
        try:
            logit = model(x)
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError(f"Hook su model.head non attivato durante il forward {spec.family}.")
        return captured[0], logit
    if spec.family == "swin3d":
        h = model.norm(model.features(model.pos_drop(model.patch_embed(x))))
        h = h.permute(0, 4, 1, 2, 3)
        feat = torch.flatten(model.avgpool(h), 1)
        return feat, model.head(feat)
    if spec.family in ("videomae", "vjepa2", "timesformer", "dinov2_temporal", "siglip_temporal"):
        feat = model.extract_features(x)
        return feat, model.head(feat)
    raise ValueError(f"Estrazione feature non supportata per la famiglia '{spec.family}'.")


def build_action_model(
    name: str = "r2plus1d_18",
    pretrained: bool = True,
    num_classes: int = 1,
    dropout: float = 0.3,
    fusion_dim: int = 128,
    branch_dropout: float = 0.2,
    init_s3d_weight: float = 0.6,
    hf_config: dict[str, Any] | None = None,
) -> nn.Module:
    """Costruisce il modello di Action Recognition con testa Dropout + Linear/Conv3d.

    Con ``pretrained=False`` passa ``weights=None`` (nessun download a runtime).
    Output: logits grezzi di shape ``(B, num_classes)``.
    """
    spec = get_model_spec(name)
    if spec.family == "dual_fusion":
        return DualS3DR2Plus1DFusion(
            pretrained=pretrained,
            num_classes=num_classes,
            dropout=dropout,
            fusion_dim=fusion_dim,
            branch_dropout=branch_dropout,
            init_s3d_weight=init_s3d_weight,
        )
    if spec.family == "videomae":
        return VideoMAEActionModel(
            model_name=name,
            hf_repo=spec.hf_repo,
            pretrained=pretrained,
            num_classes=num_classes,
            dropout=dropout,
            hf_config=hf_config,
        )
    if spec.family == "vjepa2":
        return VJEPA2ActionModel(
            model_name=name,
            hf_repo=spec.hf_repo,
            pretrained=pretrained,
            num_classes=num_classes,
            dropout=dropout,
            hf_config=hf_config,
        )
    if spec.family == "timesformer":
        return TimesformerActionModel(
            model_name=name,
            hf_repo=spec.hf_repo,
            pretrained=pretrained,
            num_classes=num_classes,
            dropout=dropout,
            hf_config=hf_config,
        )
    if spec.family in ("dinov2_temporal", "siglip_temporal"):
        return ImageBackboneTemporalActionModel(
            model_name=name,
            family=spec.family,
            hf_repo=spec.hf_repo,
            pretrained=pretrained,
            num_classes=num_classes,
            dropout=dropout,
            hf_config=hf_config,
        )
    weights = spec.weights if pretrained else None
    model = spec.builder(weights=weights)
    _replace_head(model, spec, num_classes=num_classes, dropout=dropout)
    return model


def _set_module_grad(module: nn.Module, requires_grad: bool) -> None:
    """Imposta requires_grad su tutti i parametri di un sottomodulo."""
    for param in module.parameters():
        param.requires_grad = requires_grad


def set_trainable_stage(
    model: nn.Module,
    model_name: str,
    stage: str,
    unfreeze_blocks: int | None = None,
) -> None:
    """Configura quali blocchi sono addestrabili per il fine-tuning graduale.

    - ``"head"`` (Stadio A): congela tutto il backbone, allena solo la testa finale.
    - ``"partial"`` (Stadio B): sblocca solo i blocchi profondi + testa per ridurre
      l'overfitting sugli sfondi OOD.
    - ``"all"``: sblocca l'intera rete.
    """
    spec = get_model_spec(model_name)
    if stage == "all":
        _set_module_grad(model, True)
        if spec.family == "videomae":
            _set_videomae_grad_checkpointing(model, True)
        elif spec.family == "vjepa2":
            _set_vjepa2_grad_checkpointing(model, True)
        elif spec.family == "timesformer":
            _set_timesformer_grad_checkpointing(model, True)
        elif spec.family in ("dinov2_temporal", "siglip_temporal"):
            _set_vision_grad_checkpointing(model, True)
        return

    if stage not in ("head", "partial"):
        raise ValueError(f"Stage '{stage}' non valido. Usa 'head', 'partial' o 'all'.")

    _set_module_grad(model, False)
    _set_module_grad(getattr(model, spec.head_attr), True)
    if spec.family == "videomae":
        _set_module_grad(model.fc_norm, True)
    elif spec.family == "swin3d" and hasattr(model, "norm"):
        _set_module_grad(model.norm, True)

    if spec.family in ("dinov2_temporal", "siglip_temporal"):
        _set_module_grad(model.frame_proj, True)
        model.pos_emb.requires_grad = True
        _set_module_grad(model.temporal_encoder, True)
        _set_module_grad(model.temporal_norm, True)
        _set_module_grad(model.attn_pool, True)

    if stage == "head":
        if spec.family == "videomae":
            _set_videomae_grad_checkpointing(model, False)
        elif spec.family == "vjepa2":
            _set_vjepa2_grad_checkpointing(model, False)
        elif spec.family == "timesformer":
            _set_timesformer_grad_checkpointing(model, False)
        elif spec.family in ("dinov2_temporal", "siglip_temporal"):
            _set_vision_grad_checkpointing(model, False)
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
    elif spec.family == "swin3d":
        # Sblocca gli ultimi 2 blocchi di Stage 3 + PatchMerging3 + Stage 4 (~33.8M / 88M)
        if len(model.features) >= 7:
            for block in model.features[4][-2:]:
                _set_module_grad(block, True)
            for block in model.features[5:]:
                _set_module_grad(block, True)
        else:
            for block in model.features[len(model.features) // 2 :]:
                _set_module_grad(block, True)
        if hasattr(model, "norm"):
            _set_module_grad(model.norm, True)
    elif spec.family == "dual_fusion":
        # Sblocca solo gli ultimi blocchi profondi di S3D + layer4 di R(2+1)D (+ testa fusion)
        n_s3d = len(model.s3d.features)
        for block in model.s3d.features[n_s3d - 3 :]:
            _set_module_grad(block, True)
        _set_module_grad(model.s3d.classifier, True)
        _set_module_grad(model.r2p1d.layer4, True)
        _set_module_grad(model.r2p1d.fc, True)
    elif spec.family == "videomae":
        layers = model.videomae.encoder.layer
        n_req = 4 if unfreeze_blocks is None else max(1, int(unfreeze_blocks))
        n_unfreeze = min(n_req, len(layers))
        for block in layers[-n_unfreeze:]:
            _set_module_grad(block, True)
        if getattr(model.videomae, "layernorm", None) is not None:
            _set_module_grad(model.videomae.layernorm, True)
        _set_videomae_grad_checkpointing(model, True)
    elif spec.family == "vjepa2":
        _set_module_grad(model.pooler, True)
        layers = _vjepa2_encoder_layers(model)
        n_req = 4 if unfreeze_blocks is None else max(0, int(unfreeze_blocks))
        if n_req > 0 and len(layers) > 0:
            n_unfreeze = min(n_req, len(layers))
            for block in layers[-n_unfreeze:]:
                _set_module_grad(block, True)
            ln = _vjepa2_encoder_layernorm(model)
            if ln is not None:
                _set_module_grad(ln, True)
            _set_vjepa2_grad_checkpointing(model, True)
        else:
            _set_vjepa2_grad_checkpointing(model, False)
    elif spec.family == "timesformer":
        layers = model.timesformer.encoder.layer
        n_req = 4 if unfreeze_blocks is None else max(1, int(unfreeze_blocks))
        n_unfreeze = min(n_req, len(layers))
        for block in layers[-n_unfreeze:]:
            _set_module_grad(block, True)
        if getattr(model.timesformer, "layernorm", None) is not None:
            _set_module_grad(model.timesformer.layernorm, True)
        _set_timesformer_grad_checkpointing(model, True)
    elif spec.family in ("dinov2_temporal", "siglip_temporal"):
        layers = _vision_encoder_layers(model.vision)
        n_req = 4 if unfreeze_blocks is None else max(0, int(unfreeze_blocks))
        if n_req > 0 and len(layers) > 0:
            n_unfreeze = min(n_req, len(layers))
            for block in layers[-n_unfreeze:]:
                _set_module_grad(block, True)
            for mod in _vision_post_modules(model.vision):
                _set_module_grad(mod, True)
            _set_vision_grad_checkpointing(model, True)
        else:
            _set_vision_grad_checkpointing(model, False)


def get_optimizer_param_groups(
    model: nn.Module,
    model_name: str,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float = 1e-4,
    layer_decay: float = 1.0,
) -> list[dict[str, Any]]:
    """Costruisce i param_groups per AdamW con LR differenziato backbone/testa (e opzionale LLRD)."""
    spec = get_model_spec(model_name)
    head_prefix = f"{spec.head_attr}."
    use_llrd = (
        spec.family in ("videomae", "vjepa2", "timesformer", "dinov2_temporal", "siglip_temporal")
        and 0.0 < float(layer_decay) < 1.0
    )
    if not use_llrd:
        n_layers = 0
    elif spec.family == "videomae":
        n_layers = len(model.videomae.encoder.layer)
    elif spec.family == "timesformer":
        n_layers = len(model.timesformer.encoder.layer)
    elif spec.family in ("dinov2_temporal", "siglip_temporal"):
        n_layers = len(_vision_encoder_layers(model.vision))
    else:
        n_layers = len(_vjepa2_encoder_layers(model))

    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = (
            param_name.startswith(head_prefix)
            or (spec.family == "videomae" and param_name.startswith("fc_norm."))
            or (spec.family == "swin3d" and param_name.startswith("norm."))
            or (
                spec.family in ("dinov2_temporal", "siglip_temporal")
                and (
                    param_name == "pos_emb"
                    or param_name.startswith(("frame_proj.", "temporal_encoder.", "temporal_norm.", "attn_pool."))
                )
            )
        )
        if is_head:
            lr = head_lr
        elif spec.family == "vjepa2" and param_name.startswith("pooler."):
            lr = float(backbone_lr)
        elif use_llrd and spec.family == "videomae" and param_name.startswith("videomae.encoder.layer."):
            layer_idx = int(param_name.split(".")[3])
            depth = max(0, (n_layers - 1) - layer_idx)
            lr = float(backbone_lr) * (float(layer_decay) ** depth)
        elif use_llrd and spec.family == "videomae" and param_name.startswith("videomae.embeddings."):
            lr = float(backbone_lr) * (float(layer_decay) ** n_layers)
        elif use_llrd and spec.family == "vjepa2" and (
            param_name.startswith("vjepa2.encoder.layer.")
            or param_name.startswith("vjepa2.encoder.layers.")
        ):
            layer_idx = int(param_name.split(".")[3])
            depth = max(0, (n_layers - 1) - layer_idx) + 1
            lr = float(backbone_lr) * (float(layer_decay) ** depth)
        elif use_llrd and spec.family == "vjepa2" and (
            param_name.startswith("vjepa2.encoder.layernorm.")
            or param_name.startswith("vjepa2.layernorm.")
        ):
            lr = float(backbone_lr) * float(layer_decay)
        elif use_llrd and spec.family == "vjepa2" and (
            param_name.startswith("vjepa2.encoder.embeddings.")
            or param_name.startswith("vjepa2.embeddings.")
        ):
            lr = float(backbone_lr) * (float(layer_decay) ** (n_layers + 1))
        elif use_llrd and spec.family == "timesformer" and param_name.startswith("timesformer.encoder.layer."):
            layer_idx = int(param_name.split(".")[3])
            depth = max(0, (n_layers - 1) - layer_idx)
            lr = float(backbone_lr) * (float(layer_decay) ** depth)
        elif use_llrd and spec.family == "timesformer" and param_name.startswith("timesformer.embeddings."):
            lr = float(backbone_lr) * (float(layer_decay) ** n_layers)
        elif use_llrd and spec.family == "timesformer" and param_name.startswith("timesformer.layernorm."):
            lr = float(backbone_lr)
        elif use_llrd and spec.family in ("dinov2_temporal", "siglip_temporal") and param_name.startswith("vision.encoder.layer."):
            layer_idx = int(param_name.split(".")[3])
            depth = max(0, (n_layers - 1) - layer_idx)
            lr = float(backbone_lr) * (float(layer_decay) ** depth)
        elif use_llrd and spec.family in ("dinov2_temporal", "siglip_temporal") and param_name.startswith("vision.vision_model.encoder.layers."):
            layer_idx = int(param_name.split(".")[4])
            depth = max(0, (n_layers - 1) - layer_idx)
            lr = float(backbone_lr) * (float(layer_decay) ** depth)
        elif use_llrd and spec.family in ("dinov2_temporal", "siglip_temporal") and param_name.startswith(
            ("vision.embeddings.", "vision.vision_model.embeddings.")
        ):
            lr = float(backbone_lr) * (float(layer_decay) ** n_layers)
        elif use_llrd and spec.family in ("dinov2_temporal", "siglip_temporal") and param_name.startswith(
            ("vision.layernorm.", "vision.vision_model.post_layernorm.", "vision.vision_model.head.")
        ):
            lr = float(backbone_lr)
        else:
            lr = float(backbone_lr)
        # Bias, positional embeddings e parametri di normalizzazione (1D) senza weight decay
        wd = 0.0 if (param.ndim <= 1 or param_name.endswith(".bias") or param_name == "pos_emb") else weight_decay
        buckets.setdefault((lr, wd), []).append(param)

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
    effective_name = str(getattr(model, "backbone_name", model_name))
    spec = get_model_spec(effective_name)
    payload: dict[str, Any] = {
        "model_name": effective_name,
        "num_classes": num_classes,
        "dropout": dropout,
        "img_size": spec.img_size,
        "mean": list(spec.mean),
        "std": list(spec.std),
        "config": _sanitize_for_checkpoint(config_dict or {}),
        "state_dict": model.state_dict(),
    }
    if hasattr(model, "backbone") and hasattr(model, "temporal_head") and hasattr(model, "temporal_cfg"):
        payload["base_model_name"] = effective_name
        payload["temporal_head_cfg"] = _sanitize_for_checkpoint(model.temporal_cfg)
    if isinstance(model, DualS3DR2Plus1DFusion):
        payload["fusion_dim"] = model.fusion_dim
        payload["branch_dropout"] = model.branch_dropout
    base = getattr(model, "backbone", model)
    if hasattr(base, "videomae") and hasattr(base.videomae, "config"):
        payload["hf_config"] = _sanitize_for_checkpoint(base.videomae.config.to_dict())
    elif hasattr(base, "vjepa2") and hasattr(base.vjepa2, "config"):
        payload["hf_config"] = _sanitize_for_checkpoint(base.vjepa2.config.to_dict())
    elif hasattr(base, "timesformer") and hasattr(base.timesformer, "config"):
        payload["hf_config"] = _sanitize_for_checkpoint(base.timesformer.config.to_dict())
    elif hasattr(base, "vision") and hasattr(base.vision, "config"):
        payload["hf_config"] = _sanitize_for_checkpoint(base.vision.config.to_dict())
    if extra:
        payload["extra"] = _sanitize_for_checkpoint(extra)
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    half: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Carica un checkpoint locale costruendo il modello su CPU con weights=None (offline, zero doppio picco VRAM)."""
    target_device = torch.device(device)
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    state_dict = ckpt.pop("state_dict")
    model_name = ckpt["model_name"]
    num_classes = int(ckpt.get("num_classes", 1))
    dropout = float(ckpt.get("dropout", 0.3))
    fusion_dim = int(ckpt.get("fusion_dim", 128))
    branch_dropout = float(ckpt.get("branch_dropout", 0.2))
    hf_config = ckpt.get("hf_config")

    if "temporal_head_cfg" in ckpt:
        from src.temporal_head import CausalTemporalActionModel, CausalTemporalHead

        backbone_name = str(ckpt.get("base_model_name", model_name))
        backbone = build_action_model(
            name=backbone_name,
            pretrained=False,
            num_classes=num_classes,
            dropout=dropout,
            hf_config=hf_config,
        )
        t_cfg = dict(ckpt["temporal_head_cfg"])
        head = CausalTemporalHead(**t_cfg)
        model = CausalTemporalActionModel(
            backbone=backbone,
            backbone_name=backbone_name,
            temporal_head=head,
            temporal_cfg=t_cfg,
        )
    else:
        model = build_action_model(
            name=model_name,
            pretrained=False,
            num_classes=num_classes,
            dropout=dropout,
            fusion_dim=fusion_dim,
            branch_dropout=branch_dropout,
            hf_config=hf_config,
        )
    model.load_state_dict(state_dict)
    del state_dict
    if half and target_device.type == "cuda":
        model.half()
    model.to(target_device)
    model.eval()

    return model, ckpt


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Restituisce (parametri_addestrabili, parametri_totali)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def logits_to_dump_prob(logits: torch.Tensor) -> torch.Tensor:
    """Converte logits binari `(N, 1)` o 3-classi `(N, 3)` in probabilita' `p_dump` in `[0, 1]`."""
    if logits.ndim == 2 and logits.shape[-1] >= 2:
        return (1.0 - torch.softmax(logits.float(), dim=-1)[:, 0]).clamp(0.0, 1.0)
    return torch.sigmoid(logits.reshape(-1).float())
