"""Esperimento #3: Actor-Anchored Zoom (YOLO leggero + V-JEPA 2 v4, zero ri-training, val/ intoccato).

Risolve il limite del Motion-Zoom grezzo (che puo' inseguire un'auto sullo sfondo) centrando il crop
sugli attori reali (person/bicycle/car/motorcycle/truck) pesati per movimento locale nel chunk.

Uso (Colab):
    python -u eval_actor_zoom_oof.py --run-folds 0 --fp16
    python -u eval_actor_zoom_oof.py --run-folds 0 1 2 3 4 --fp16
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

import config
import eval as ev
from run_cv import evaluate_pooled, make_stratified_folds
from src.dataset import load_video_records
from src.detector_tracker import ACTIVE_COCO_CLASSES, resolve_yolo_weights
from src.model import load_checkpoint, logits_to_dump_prob
from src.tta_zoom import (
    _clip_to_tensor,
    combine_tta_zoom_prob,
    compute_motion_crop_box,
    crop_and_resize_clip,
)

RawRows = dict[str, list[list[float]]]
Chunks = dict[str, list[tuple[float, float, float]]]


def _compute_motion_energy_map(frames_rgb: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    """Calcola mappa di energia di movimento (max width 160) e relativo picco."""
    if not frames_rgb:
        raise ValueError("frames_rgb non puo' essere vuoto.")
    h, w = frames_rgb[0].shape[:2]
    sw = min(w, 160)
    sh = max(16, int(round(h * sw / max(1, w))))
    if len(frames_rgb) < 2:
        return np.zeros((sh, sw), dtype=np.float32), 0.0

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
    return energy, float(energy.max())


def _clamped_crop_box(w: int, h: int, cx: float, cy: float, zoom_frac: float) -> tuple[int, int, int, int]:
    cw = max(16, min(w, int(round(w * float(zoom_frac)))))
    ch = max(16, min(h, int(round(h * float(zoom_frac)))))
    x1 = max(0, min(w - cw, int(round(cx - 0.5 * cw))))
    y1 = max(0, min(h - ch, int(round(cy - 0.5 * ch))))
    return (x1, y1, x1 + cw, y1 + ch)


def select_actor_crop_box(
    frames_rgb: Sequence[np.ndarray],
    detections: Sequence[tuple[int, float, tuple[int, int, int, int]]],
    zoom_frac: float = 0.55,
    min_motion: float = 5.0,
) -> tuple[tuple[int, int, int, int], bool, float]:
    """Seleziona il crop centrato sull'attore piu' attivo (fallback a Motion-Zoom se nessun attore)."""
    if not frames_rgb:
        raise ValueError("frames_rgb non puo' essere vuoto.")

    h, w = frames_rgb[0].shape[:2]
    energy, peak = _compute_motion_energy_map(frames_rgb)
    sh, sw = energy.shape

    active_dets = [d for d in detections if int(d[0]) in ACTIVE_COCO_CLASSES]
    if not active_dets:
        box, m_peak = compute_motion_crop_box(frames_rgb, zoom_frac=zoom_frac, min_motion=min_motion)
        return box, False, float(m_peak)

    sx = sw / float(max(1, w))
    sy = sh / float(max(1, h))
    best_score = -1.0
    best_center = (w / 2.0, h / 2.0)
    best_motion = 0.0

    for cls_id, conf, (bx1, by1, bx2, by2) in active_dets:
        ex1 = max(0, min(sw - 1, int(math.floor(float(bx1) * sx))))
        ey1 = max(0, min(sh - 1, int(math.floor(float(by1) * sy))))
        ex2 = max(ex1 + 1, min(sw, int(math.ceil(float(bx2) * sx))))
        ey2 = max(ey1 + 1, min(sh, int(math.ceil(float(by2) * sy))))
        local_motion = float(energy[ey1:ey2, ex1:ex2].mean())
        priority = 1.5 if int(cls_id) == 0 else 1.0
        score = priority * float(conf) * (local_motion + 0.5)
        if score > best_score:
            best_score = score
            best_center = (0.5 * (float(bx1) + float(bx2)), 0.5 * (float(by1) + float(by2)))
            best_motion = local_motion

    box = _clamped_crop_box(w, h, best_center[0], best_center[1], zoom_frac=zoom_frac)
    return box, True, float(best_motion)


def combine_actor_zoom_prob(
    p_full: float,
    p_flip: float,
    p_mzoom: float,
    m_peak: float,
    p_azoom: float,
    has_actor: bool,
    actor_motion: float,
    mode: str = "actor",
    zoom_weight: float = 0.25,
    zoom_gate: float = 8.0,
    actor_motion_gate: float = 1.5,
) -> float:
    """Combina Flip-TTA con Motion-Zoom e Actor-Anchored Zoom secondo `mode`."""
    p_tta = 0.5 * (float(p_full) + float(p_flip))
    w = min(max(float(zoom_weight), 0.0), 1.0)
    if mode == "full":
        return float(p_full)
    if mode == "motion":
        return combine_tta_zoom_prob(
            p_full, p_flip, p_mzoom, m_peak, zoom_weight=w, zoom_gate=zoom_gate
        )
    if w <= 0.0:
        return p_tta

    actor_ok = bool(has_actor) and float(actor_motion) >= float(actor_motion_gate)
    motion_ok = float(m_peak) >= float(zoom_gate)

    if mode == "actor":
        if actor_ok:
            return (1.0 - w) * p_tta + w * float(p_azoom)
        if motion_ok:
            return (1.0 - w) * p_tta + w * float(p_mzoom)
        return p_tta
    if mode == "hybrid":
        if actor_ok and motion_ok:
            return (1.0 - w) * p_tta + w * (0.5 * float(p_mzoom) + 0.5 * float(p_azoom))
        if actor_ok:
            return (1.0 - w) * p_tta + w * float(p_azoom)
        if motion_ok:
            return (1.0 - w) * p_tta + w * float(p_mzoom)
        return p_tta
    if mode == "actor_only":
        if bool(has_actor):
            return (1.0 - w) * p_tta + w * float(p_azoom)
        return p_tta
    raise ValueError(f"Modalita' non valida: {mode!r}")


def _detect_actors_on_keyframes(
    yolo_model: Any,
    frames_rgb: Sequence[np.ndarray],
    conf: float = 0.25,
) -> list[tuple[int, float, tuple[int, int, int, int]]]:
    """Esegue YOLO su 3 keyframe (inizio, centro, fine) del chunk."""
    if not frames_rgb:
        return []
    key_indices = sorted({0, len(frames_rgb) // 2, len(frames_rgb) - 1})
    active_ids = sorted(ACTIVE_COCO_CLASSES)
    dets: list[tuple[int, float, tuple[int, int, int, int]]] = []
    for ki in key_indices:
        bgr = cv2.cvtColor(frames_rgb[ki], cv2.COLOR_RGB2BGR)
        results = yolo_model.predict(
            source=bgr, classes=active_ids, conf=conf, imgsz=640, verbose=False
        )
        if not results:
            continue
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        cls_arr = boxes.cls.detach().cpu().numpy()
        conf_arr = boxes.conf.detach().cpu().numpy()
        for b, c, cf in zip(xyxy_arr, cls_arr, conf_arr):
            dets.append((int(c), float(cf), (int(b[0]), int(b[1]), int(b[2]), int(b[3]))))
    return dets


def _predict_chunk_4view(
    model: torch.nn.Module,
    yolo_model: Any,
    frames_orig_rgb: Sequence[np.ndarray],
    img_size: int,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    zoom_frac: float = 0.55,
    min_motion: float = 5.0,
) -> tuple[float, float, float, float, float, bool, float]:
    full_clip = [cv2.resize(fr, (img_size, img_size), interpolation=cv2.INTER_AREA) for fr in frames_orig_rgb]
    m_box, m_peak = compute_motion_crop_box(frames_orig_rgb, zoom_frac=zoom_frac, min_motion=min_motion)
    dets = _detect_actors_on_keyframes(yolo_model, frames_orig_rgb)
    a_box, has_actor, actor_motion = select_actor_crop_box(
        frames_orig_rgb, dets, zoom_frac=zoom_frac, min_motion=min_motion
    )

    m_clip = crop_and_resize_clip(frames_orig_rgb, m_box, img_size=img_size)
    a_clip = crop_and_resize_clip(frames_orig_rgb, a_box, img_size=img_size)

    full_t = _clip_to_tensor(full_clip, mean_t, std_t, device)
    flip_t = torch.flip(full_t, dims=[-1])
    m_t = _clip_to_tensor(m_clip, mean_t, std_t, device)
    a_t = _clip_to_tensor(a_clip, mean_t, std_t, device)
    batch = torch.cat([full_t, flip_t, m_t, a_t], dim=0)

    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.is_floating_point() and batch.dtype != first_param.dtype:
        batch = batch.to(dtype=first_param.dtype)

    use_amp = device.type == "cuda"
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        probs = logits_to_dump_prob(model(batch)).detach().cpu().tolist()
    return (
        float(probs[0]),
        float(probs[1]),
        float(probs[2]),
        float(m_peak),
        float(probs[3]),
        bool(has_actor),
        float(actor_motion),
    )


def extract_actor_zoom_for_video(
    video_path: Path,
    model: torch.nn.Module,
    yolo_model: Any,
    meta: dict[str, Any],
    device: torch.device,
    zoom_frac: float = 0.55,
    min_motion: float = 5.0,
) -> list[list[float]]:
    cfg = meta.get("config", {})
    clip_len = int(cfg.get("clip_len", config.CLIP_LEN))
    target_fps = float(cfg.get("target_fps", config.TARGET_FPS))
    img_size = int(cfg.get("img_size", meta.get("img_size", config.IMG_SIZE)))
    stride_sec = float(cfg.get("stride_sec", config.STRIDE_SEC))
    stride_steps = max(1, int(round(stride_sec * target_fps)))
    mean_t = torch.tensor(meta.get("mean", cfg.get("mean", config.MEAN)), dtype=torch.float32).view(3, 1, 1, 1)
    std_t = torch.tensor(meta.get("std", cfg.get("std", config.STD)), dtype=torch.float32).view(3, 1, 1, 1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = 30.0

    orig_buf: deque[np.ndarray] = deque(maxlen=clip_len)
    time_buf: deque[float] = deque(maxlen=clip_len)
    out: list[list[float]] = []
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
                orig_buf.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                time_buf.append(ts)
                samples_since_eval += 1
                next_sample_t += 1.0 / target_fps

                if len(time_buf) == clip_len and samples_since_eval >= stride_steps:
                    t0 = float(time_buf[0])
                    t1 = float(max(t0 + clip_len / target_fps, ts))
                    pf, pfl, pmz, mpk, paz, h_act, a_mot = _predict_chunk_4view(
                        model, yolo_model, list(orig_buf), img_size, mean_t, std_t, device,
                        zoom_frac=zoom_frac, min_motion=min_motion,
                    )
                    out.append([t0, t1, pf, pfl, pmz, mpk, paz, 1.0 if h_act else 0.0, a_mot])
                    samples_since_eval = 0
    finally:
        cap.release()

    if len(time_buf) > 0 and (len(out) == 0 or samples_since_eval >= max(1, clip_len // 3)):
        frames = list(orig_buf)
        while len(frames) < clip_len:
            frames.append(frames[-1])
        pf, pfl, pmz, mpk, paz, h_act, a_mot = _predict_chunk_4view(
            model, yolo_model, frames, img_size, mean_t, std_t, device,
            zoom_frac=zoom_frac, min_motion=min_motion,
        )
        out.append([float(time_buf[0]), float(last_timestamp), pf, pfl, pmz, mpk, paz, 1.0 if h_act else 0.0, a_mot])
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Esperimento #3: Actor-Anchored Zoom (YOLO + V-JEPA 2 v4 OOF)")
    p.add_argument("--vj-dir", type=Path, default=Path("results_cv/vjepa2_vitl_ssv2_v4"))
    p.add_argument("--vm-dir", type=Path, default=Path("results_cv/videomae_base_ssv2_v4_llrd"))
    p.add_argument("--out-dir", type=Path, default=Path("results_cv/actor_zoom_vj_v4"))
    p.add_argument("--yolo-weights", type=str, default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--run-folds", type=int, nargs="+", default=[0])
    p.add_argument("--zoom-frac", type=float, default=0.55)
    p.add_argument("--zoom-gate", type=float, default=8.0)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--seed", type=int, default=config.SEED)
    return p.parse_args()


def main() -> None:
    from eval_tta_zoom import _row_day_night

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    folds = make_stratified_folds(load_video_records(config.TRAIN_DIR), args.folds, args.seed)

    raw_pooled: RawRows = {}
    vm_pooled: Chunks = {}
    yolo_model: Any = None

    for k in args.run_folds:
        cache_fp = args.out_dir / f"actor_zoom_fold{k}.json"
        if cache_fp.is_file() and not args.recompute:
            fold_data = json.loads(cache_fp.read_text(encoding="utf-8"))
            print(f"[fold {k}] riuso cache {cache_fp.name} ({len(fold_data)} video).")
        else:
            if yolo_model is None:
                from ultralytics import YOLO

                yw = resolve_yolo_weights(args.yolo_weights)
                print(f"[YOLO] Carico detector leggero: {yw}")
                yolo_model = YOLO(yw)
            ckpt = args.vj_dir / f"fold{k}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Checkpoint mancante: {ckpt}")
            print(f"[fold {k}] estraggo Actor-Anchored Zoom su {len(folds[k])} video...")
            m, meta = load_checkpoint(ckpt, device=device, half=args.fp16)
            m.eval()
            fold_data = {}
            try:
                for idx, rec in enumerate(folds[k], 1):
                    fold_data[rec.stem] = extract_actor_zoom_for_video(
                        rec.video_path, m, yolo_model, meta, device, zoom_frac=args.zoom_frac
                    )
                    if idx % 20 == 0 or idx == len(folds[k]):
                        print(f"    elaborati {idx}/{len(folds[k])} video...")
            finally:
                del m
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            cache_fp.write_text(json.dumps(fold_data), encoding="utf-8")
        raw_pooled.update(fold_data)

        vm_fp = args.vm_dir / f"oof_fold{k}.json"
        if vm_fp.is_file():
            for s, rows in json.loads(vm_fp.read_text(encoding="utf-8")).items():
                vm_pooled[s] = [(float(r[0]), float(r[1]), float(r[2])) for r in rows]

    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {s: gt_all[s] for s in raw_pooled if s in gt_all}

    def _mk(mode: str, wz: float) -> Chunks:
        return {
            s: [
                (
                    float(r[0]),
                    float(r[1]),
                    combine_actor_zoom_prob(
                        r[2], r[3], r[4], r[5], r[6], bool(r[7] > 0.5), r[8],
                        mode=mode, zoom_weight=wz, zoom_gate=args.zoom_gate,
                    ),
                )
                for r in rows
            ]
            for s, rows in raw_pooled.items()
        }

    variants = [
        ("Full", _mk("full", 0.0)),
        ("Motion-Z(0.25)", _mk("motion", 0.25)),
        ("Actor-Z(0.25)", _mk("actor", 0.25)),
        ("Actor-Z(0.35)", _mk("actor", 0.35)),
        ("Hybrid-Z(0.25)", _mk("hybrid", 0.25)),
        ("ActorOnly-Z(0.25)", _mk("actor_only", 0.25)),
    ]

    tot_chunks = sum(len(rows) for rows in raw_pooled.values())
    actor_chunks = sum(1 for rows in raw_pooled.values() for r in rows if r[7] > 0.5)
    print(f"\nCopertura actor detection: {actor_chunks}/{tot_chunks} chunk ({100.0 * actor_chunks / max(1, tot_chunks):.1f}%)")

    print(f"\n=== SINGOLO V-JEPA 2 v4 — ACTOR-ANCHORED ZOOM (n={len(gt)}) ===")
    for lbl, ch in variants:
        for thr in (0.45, 0.50):
            print(" ", _row_day_night(f"{lbl} @{thr:.2f}", evaluate_pooled(ch, gt, thr)))

    if vm_pooled:
        print(f"\n=== COPPIA 50/50 CON VideoMAE-v4 (n={len(gt)}, rif. E19 = Motion-Z0.25 @0.50) ===")
        for lbl, ch in variants[1:]:
            bl = {
                s: [
                    (ch[s][i][0], ch[s][i][1], 0.5 * ch[s][i][2] + 0.5 * vm_pooled[s][i][2])
                    for i in range(min(len(ch[s]), len(vm_pooled[s])))
                ]
                for s in sorted(set(ch) & set(vm_pooled))
            }
            for thr in (0.45, 0.50):
                print(" ", _row_day_night(f"{lbl}+VM @{thr:.2f}", evaluate_pooled(bl, gt, thr)))


if __name__ == "__main__":
    main()
