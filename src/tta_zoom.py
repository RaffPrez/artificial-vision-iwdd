"""Causal Horizontal Flip TTA + Motion-Zoom 2x basato su Frame Differencing."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch

from src.model import MODEL_REGISTRY, extract_features_and_logit, logits_to_dump_prob


def _clip_to_tensor(
    frames_rgb: Sequence[np.ndarray],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Converte 16 frame RGB uint8 in tensore (1, 3, 16, H, W) normalizzato."""
    arr = np.stack(frames_rgb, axis=0)  # (T, H, W, 3)
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous().float().div_(255.0)
    tensor = (tensor - mean_t) / std_t
    return tensor.unsqueeze(0).to(device, non_blocking=(device.type == "cuda"))


def compute_chunk_luma_chroma(frames_rgb: Sequence[np.ndarray]) -> tuple[float, float]:
    """Calcola luminanza e croma medi [0-255] sui frame RGB del chunk (100% causale)."""
    if not frames_rgb:
        raise ValueError("frames_rgb non puo' essere vuoto.")

    luma_sum = 0.0
    chroma_sum = 0.0
    for fr in frames_rgb:
        h, w = fr.shape[:2]
        if w > 160:
            sh = max(16, int(round(h * 160.0 / max(1, w))))
            small = cv2.resize(fr, (160, sh), interpolation=cv2.INTER_AREA)
        else:
            small = fr
        arr = small.astype(np.float32)
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        luma_sum += float((0.299 * r + 0.587 * g + 0.114 * b).mean())
        chroma_sum += float((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)).mean() / 3.0)

    n = float(len(frames_rgb))
    return luma_sum / n, chroma_sum / n


def is_low_light_or_ir_chunk(
    mean_luma: float | None,
    mean_chroma: float | None,
    luma_gate: float = 0.0,
    chroma_gate: float = 0.0,
) -> bool:
    """Ritorna True se il chunk e' buio (low-light) o monocromatico/IR."""
    if mean_luma is not None and float(luma_gate) > 0.0 and float(mean_luma) < float(luma_gate):
        return True
    if mean_chroma is not None and float(chroma_gate) > 0.0 and float(mean_chroma) < float(chroma_gate):
        return True
    return False


def combine_tta_zoom_prob(
    p_full: float,
    p_flip: float,
    p_zoom: float,
    motion_peak: float,
    zoom_weight: float = 0.25,
    zoom_gate: float = 8.0,
    mean_luma: float | None = None,
    luma_gate: float = 0.0,
    mean_chroma: float | None = None,
    chroma_gate: float = 0.0,
    night_skip_tta: bool = False,
    zoom_boost: bool = False,
) -> float:
    """Combina Flip-TTA e Motion-Zoom 2x (supporta gate buio/IR e modalita' boost)."""
    if is_low_light_or_ir_chunk(
        mean_luma, mean_chroma, luma_gate=luma_gate, chroma_gate=chroma_gate
    ):
        return float(p_full) if night_skip_tta else 0.5 * (float(p_full) + float(p_flip))
    p_tta = 0.5 * (float(p_full) + float(p_flip))
    if zoom_boost:
        if float(motion_peak) < float(zoom_gate):
            return p_tta
        return max(p_tta, 0.5 * p_tta + 0.5 * float(p_zoom))
    if float(zoom_weight) <= 0.0 or float(motion_peak) < float(zoom_gate):
        return p_tta
    w = min(max(float(zoom_weight), 0.0), 1.0)
    return (1.0 - w) * p_tta + w * float(p_zoom)


def compute_motion_crop_and_map(
    frames_rgb: Sequence[np.ndarray],
    zoom_frac: float = 0.55,
    min_motion: float = 5.0,
) -> tuple[tuple[int, int, int, int], float, np.ndarray]:
    """Calcola la box ``(x1, y1, x2, y2)``, il picco di movimento e la mappa energia normalizzata ``[0, 1]``."""
    if not frames_rgb:
        raise ValueError("frames_rgb non puo' essere vuoto.")

    h, w = frames_rgb[0].shape[:2]
    cw = max(16, min(w, int(round(w * float(zoom_frac)))))
    ch = max(16, min(h, int(round(h * float(zoom_frac)))))

    def _clamped_box(cx: float, cy: float) -> tuple[int, int, int, int]:
        x1 = int(round(cx - 0.5 * cw))
        y1 = int(round(cy - 0.5 * ch))
        x1 = max(0, min(w - cw, x1))
        y1 = max(0, min(h - ch, y1))
        return (x1, y1, x1 + cw, y1 + ch)

    sw = min(w, 160)
    sh = max(16, int(round(h * sw / max(1, w))))
    if len(frames_rgb) < 2:
        return _clamped_box(w / 2.0, h / 2.0), 0.0, np.zeros((sh, sw), dtype=np.float32)

    def _to_small_gray(rgb: np.ndarray) -> np.ndarray:
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)

    prev = _to_small_gray(frames_rgb[0])
    energy = np.zeros((sh, sw), dtype=np.float32)
    for fr in frames_rgb[1:]:
        cur = _to_small_gray(fr)
        energy += np.abs(cur - prev)
        prev = cur
    energy /= float(len(frames_rgb) - 1)
    energy = cv2.GaussianBlur(energy, (0, 0), sigmaX=2.5)

    peak = float(energy.max())
    norm_map = (energy / peak).astype(np.float32) if peak > 1e-6 else np.zeros_like(energy)
    if peak < float(min_motion):
        return _clamped_box(w / 2.0, h / 2.0), peak, norm_map

    mask = energy >= 0.5 * peak
    weights = np.where(mask, energy, 0.0)
    total_w = float(weights.sum())
    if total_w <= 1e-6:
        return _clamped_box(w / 2.0, h / 2.0), peak, norm_map

    ys, xs = np.mgrid[0:sh, 0:sw]
    cx_small = float((xs * weights).sum() / total_w)
    cy_small = float((ys * weights).sum() / total_w)
    cx = (cx_small + 0.5) * (w / float(sw)) - 0.5
    cy = (cy_small + 0.5) * (h / float(sh)) - 0.5
    return _clamped_box(cx, cy), peak, norm_map


def compute_motion_crop_box(
    frames_rgb: Sequence[np.ndarray],
    zoom_frac: float = 0.55,
    min_motion: float = 5.0,
) -> tuple[tuple[int, int, int, int], float]:
    """Calcola la box (x1, y1, x2, y2) centrata sul baricentro del movimento nel chunk."""
    box, peak, _ = compute_motion_crop_and_map(
        frames_rgb, zoom_frac=zoom_frac, min_motion=min_motion
    )
    return box, peak


def crop_and_resize_clip(
    frames_rgb: Sequence[np.ndarray],
    box: tuple[int, int, int, int],
    img_size: int,
) -> list[np.ndarray]:
    """Ritaglia i frame RGB su `box` e ridimensiona a (img_size, img_size)."""
    x1, y1, x2, y2 = box
    return [
        cv2.resize(fr[y1:y2, x1:x2], (img_size, img_size), interpolation=cv2.INTER_AREA)
        for fr in frames_rgb
    ]


def predict_chunk_tta_zoom(
    model: torch.nn.Module,
    frames_orig_rgb: Sequence[np.ndarray],
    img_size: int,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    zoom_frac: float = 0.55,
    min_motion: float = 5.0,
    skip_zoom: bool = False,
) -> tuple[float, float, float, float]:
    """Esegue un forward batchato [full, hflip(full), motion_zoom] (o solo [full, hflip] se skip_zoom)."""
    full_clip = [
        cv2.resize(fr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        for fr in frames_orig_rgb
    ]
    full_t = _clip_to_tensor(full_clip, mean_t, std_t, device)
    flip_t = torch.flip(full_t, dims=[-1])

    first_param = next(model.parameters(), None)
    use_amp = device.type == "cuda"
    if skip_zoom:
        batch = torch.cat([full_t, flip_t], dim=0)
        if first_param is not None and first_param.is_floating_point() and batch.dtype != first_param.dtype:
            batch = batch.to(dtype=first_param.dtype)
        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            probs = logits_to_dump_prob(model(batch)).detach().cpu().tolist()
        return float(probs[0]), float(probs[1]), float(probs[0]), 0.0

    box, peak = compute_motion_crop_box(
        frames_orig_rgb, zoom_frac=zoom_frac, min_motion=min_motion
    )
    zoom_clip = crop_and_resize_clip(frames_orig_rgb, box, img_size=img_size)
    zoom_t = _clip_to_tensor(zoom_clip, mean_t, std_t, device)
    batch = torch.cat([full_t, flip_t, zoom_t], dim=0)
    if first_param is not None and first_param.is_floating_point() and batch.dtype != first_param.dtype:
        batch = batch.to(dtype=first_param.dtype)

    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        probs = logits_to_dump_prob(model(batch)).detach().cpu().tolist()

    return float(probs[0]), float(probs[1]), float(probs[2]), float(peak)


def _extract_features_and_logit_safe(
    model: torch.nn.Module,
    model_name: str | None,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estrae ``(feat, logit)`` usando il registry se noto oppure ``extract_features`` + ``head``."""
    if model_name and model_name in MODEL_REGISTRY:
        return extract_features_and_logit(model, model_name, x)
    if hasattr(model, "extract_features") and hasattr(model, "head"):
        feat = model.extract_features(x)
        return feat, model.head(feat)
    raise ValueError(f"Impossibile estrarre feature per modello '{model_name}'.")


def predict_chunk_tta_zoom_with_feature(
    model: torch.nn.Module,
    frames_orig_rgb: Sequence[np.ndarray],
    img_size: int,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    zoom_frac: float = 0.55,
    min_motion: float = 5.0,
    skip_zoom: bool = False,
    model_name: str | None = None,
) -> tuple[float, float, float, float, torch.Tensor]:
    """Come ``predict_chunk_tta_zoom`` ma restituisce anche la feature ``full`` senza forward extra."""
    full_clip = [
        cv2.resize(fr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        for fr in frames_orig_rgb
    ]
    full_t = _clip_to_tensor(full_clip, mean_t, std_t, device)
    flip_t = torch.flip(full_t, dims=[-1])

    first_param = next(model.parameters(), None)
    use_amp = device.type == "cuda"
    if skip_zoom:
        batch = torch.cat([full_t, flip_t], dim=0)
        if first_param is not None and first_param.is_floating_point() and batch.dtype != first_param.dtype:
            batch = batch.to(dtype=first_param.dtype)
        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            feats, logits = _extract_features_and_logit_safe(model, model_name, batch)
            probs = logits_to_dump_prob(logits).detach().cpu().tolist()
        feat_full = feats[0].detach().to(dtype=torch.float32)
        return float(probs[0]), float(probs[1]), float(probs[0]), 0.0, feat_full

    box, peak = compute_motion_crop_box(
        frames_orig_rgb, zoom_frac=zoom_frac, min_motion=min_motion
    )
    zoom_clip = crop_and_resize_clip(frames_orig_rgb, box, img_size=img_size)
    zoom_t = _clip_to_tensor(zoom_clip, mean_t, std_t, device)
    batch = torch.cat([full_t, flip_t, zoom_t], dim=0)
    if first_param is not None and first_param.is_floating_point() and batch.dtype != first_param.dtype:
        batch = batch.to(dtype=first_param.dtype)

    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        feats, logits = _extract_features_and_logit_safe(model, model_name, batch)
        probs = logits_to_dump_prob(logits).detach().cpu().tolist()
    feat_full = feats[0].detach().to(dtype=torch.float32)
    return float(probs[0]), float(probs[1]), float(probs[2]), float(peak), feat_full
