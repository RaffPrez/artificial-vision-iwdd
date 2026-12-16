"""Motore Actor-Centric Crop-Tube (YOLO + ByteTrack + 1 Action Model) per MIVIA-IWDD-500.

Usato in modo identico sia in fase di estrazione dataset (train_tube.py) sia in
inferenza causale streaming (eval_tube.py), garantendo zero disallineamento train/test.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

import config
from src.detector_tracker import ACTOR_LABELS, ActorDetectorTracker, TrackedObject
from src.postprocess import ChunkDecision, OnlineDumpingPostprocessor


@dataclass
class TubeCandidate:
    """Singolo tubo spazio-temporale (finestra fissa su 16 frame) per un attore o scena."""

    track_id: int | None
    label: str
    roi: tuple[int, int, int, int]  # (x1, y1, x2, y2) in coordinate frame originale
    motion_energy: float
    hit_count: int
    last_actor_box: tuple[int, int, int, int] | None = None
    is_full_frame: bool = False


@dataclass
class TubeChunkDecision:
    """Risultato causale di un chunk da 3.2s con tracciamento dell'attore che ha fatto scattare."""

    decision: ChunkDecision
    winning_tube: TubeCandidate | None
    tube_probs: list[tuple[TubeCandidate, float]]
    waste_box: tuple[int, int, int, int] | None = None


def compute_tube_roi(
    boxes: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
    scale: float = 2.4,
    down_shift: float = 0.20,
    min_frac: float = 0.28,
) -> tuple[int, int, int, int]:
    """Calcola un ROI quadrato fisso che avvolge la traiettoria dell'attore + zona a terra.

    Mantenere la finestra spaziale FISSA sui 16 frame del chunk impedisce jitter artificiali
    e lascia lo sfondo immobile, permettendo alla rete 3D di vedere il lancio/abbandono.
    """
    arr = np.asarray(boxes, dtype=np.float32)  # (N, 4)
    if len(arr) >= 5:
        x1 = float(np.percentile(arr[:, 0], 10))
        y1 = float(np.percentile(arr[:, 1], 10))
        x2 = float(np.percentile(arr[:, 2], 90))
        y2 = float(np.percentile(arr[:, 3], 90))
    else:
        x1 = float(arr[:, 0].min())
        y1 = float(arr[:, 1].min())
        x2 = float(arr[:, 2].max())
        y2 = float(arr[:, 3].max())

    bw = max(8.0, x2 - x1)
    bh = max(8.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2) + down_shift * bh

    side = max(bw, bh) * scale
    min_side = min(frame_w, frame_h) * min_frac
    max_side = float(min(frame_w, frame_h))
    side = float(np.clip(side, min_side, max_side))

    rx1 = int(round(cx - 0.5 * side))
    ry1 = int(round(cy - 0.5 * side))
    rx2 = int(round(rx1 + side))
    ry2 = int(round(ry1 + side))

    # Sposta dentro i bordi preservando il lato quadrato
    if rx1 < 0:
        rx2 = min(frame_w, rx2 - rx1)
        rx1 = 0
    if ry1 < 0:
        ry2 = min(frame_h, ry2 - ry1)
        ry1 = 0
    if rx2 > frame_w:
        rx1 = max(0, rx1 - (rx2 - frame_w))
        rx2 = frame_w
    if ry2 > frame_h:
        ry1 = max(0, ry1 - (ry2 - frame_h))
        ry2 = frame_h

    return (rx1, ry1, max(rx1 + 1, rx2), max(ry1 + 1, ry2))


def compute_roi_motion_energy(
    frames_rgb: list[np.ndarray],
    roi: tuple[int, int, int, int],
) -> float:
    """Stima l'energia di movimento temporale dentro un ROI (distingue attori attivi da auto ferme)."""
    if len(frames_rgb) < 2:
        return 0.0
    x1, y1, x2, y2 = roi
    step = max(1, len(frames_rgb) // 6)
    samples = frames_rgb[::step]
    if len(samples) < 2:
        return 0.0
    diffs = []
    prev = cv2.resize(samples[0][y1:y2, x1:x2], (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    for fr in samples[1:]:
        cur = cv2.resize(fr[y1:y2, x1:x2], (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        diffs.append(float(np.mean(np.abs(cur - prev))))
        prev = cur
    return float(np.mean(diffs)) if diffs else 0.0


def compute_motion_roi(
    frames_rgb: list[np.ndarray],
    min_frac: float = 0.40,
) -> tuple[int, int, int, int]:
    """Fallback senza YOLO: trova il ROI quadrato centrato sulla zona con piu' movimento."""
    h, w = frames_rgb[0].shape[:2]
    if len(frames_rgb) < 2:
        return (0, 0, w, h)

    small_w, small_h = 96, 64
    acc = np.zeros((small_h, small_w), dtype=np.float32)
    prev = cv2.cvtColor(cv2.resize(frames_rgb[0], (small_w, small_h)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    for fr in frames_rgb[1::2]:
        cur = cv2.cvtColor(cv2.resize(fr, (small_w, small_h)), cv2.COLOR_RGB2GRAY).astype(np.float32)
        acc += np.abs(cur - prev)
        prev = cur

    max_v = float(acc.max())
    if max_v < 15.0:
        return (0, 0, w, h)

    mask = acc >= (0.45 * max_v)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0, w, h)

    x1 = int(xs.min() * w / small_w)
    x2 = int((xs.max() + 1) * w / small_w)
    y1 = int(ys.min() * h / small_h)
    y2 = int((ys.max() + 1) * h / small_h)
    return compute_tube_roi([(x1, y1, x2, y2)], w, h, scale=1.8, down_shift=0.10, min_frac=min_frac)


def crop_clip_to_roi(
    frames_rgb: list[np.ndarray],
    roi: tuple[int, int, int, int],
    img_size: int = 224,
) -> list[np.ndarray]:
    """Ritaglia tutti i 16 frame del chunk al ROI fisso e ridimensiona a (img_size, img_size)."""
    x1, y1, x2, y2 = roi
    return [
        cv2.resize(fr[y1:y2, x1:x2], (img_size, img_size), interpolation=cv2.INTER_AREA)
        for fr in frames_rgb
    ]


def localize_dropped_object_in_roi(
    frames_rgb: list[np.ndarray],
    roi: tuple[int, int, int, int],
    actor_final_box: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int] | None:
    """Localizza il rifiuto appena lasciato SOLO dentro il ROI dell'attore che ha fatto scattare.

    Confronta l'inizio e la fine del chunk dentro il ROI escludendo la box finale dell'attore:
    in questo modo non genera falsi box sul resto della scena.
    """
    if len(frames_rgb) < 6:
        return None
    x1, y1, x2, y2 = roi
    rw, rh = x2 - x1, y2 - y1
    if rw < 16 or rh < 16:
        return None

    start_patch = np.median(np.stack([fr[y1:y2, x1:x2] for fr in frames_rgb[:3]], axis=0), axis=0)
    end_patch = np.median(np.stack([fr[y1:y2, x1:x2] for fr in frames_rgb[-3:]], axis=0), axis=0)

    diff = np.mean(np.abs(end_patch.astype(np.float32) - start_patch.astype(np.float32)), axis=2)
    thr = max(22.0, float(np.percentile(diff, 92)))
    mask = (diff >= thr).astype(np.uint8) * 255

    # Maschera la posizione finale dell'attore per isolare cio' che e' rimasto a terra
    if actor_final_box is not None:
        ax1, ay1, ax2, ay2 = actor_final_box
        lx1 = max(0, ax1 - x1)
        ly1 = max(0, ay1 - y1)
        lx2 = min(rw, ax2 - x1)
        ly2 = min(rh, ay2 - y1)
        if lx2 > lx1 and ly2 > ly1:
            mask[ly1:ly2, lx1:lx2] = 0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    roi_area = float(rw * rh)
    best_box = None
    best_area = 0.0
    for lbl in range(1, n_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < max(20.0, 0.0015 * roi_area) or area > 0.35 * roi_area:
            continue
        if area > best_area:
            best_area = area
            pad = 6
            best_box = (
                max(0, x1 + bx - pad),
                max(0, y1 + by - pad),
                x1 + bx + bw + pad,
                y1 + by + bh + pad,
            )
    return best_box


def build_chunk_tubes(
    frames_rgb: list[np.ndarray],
    tracks_per_frame: list[list[TrackedObject]],
    max_actors: int = 4,
    min_hits: int = 2,
    scale: float = 2.4,
    include_full_frame: bool = False,
) -> list[TubeCandidate]:
    """Costruisce i tubi candidati per gli attori attivi nel chunk di 16 frame."""
    h, w = frames_rgb[0].shape[:2]
    by_tid: dict[int, list[TrackedObject]] = defaultdict(list)

    for frame_tracks in tracks_per_frame:
        for obj in frame_tracks:
            if obj.is_waste or obj.label not in ACTOR_LABELS:
                continue
            tid = obj.track_id if obj.track_id is not None else -1
            by_tid[tid].append(obj)

    candidates: list[TubeCandidate] = []
    for tid, objs in by_tid.items():
        if tid < 0 or len(objs) < min_hits:
            continue
        boxes = [o.xyxy for o in objs]
        roi = compute_tube_roi(boxes, w, h, scale=scale)
        energy = compute_roi_motion_energy(frames_rgb, roi)
        # Etichetta piu' frequente della traccia
        labels = [o.label for o in objs]
        main_label = max(set(labels), key=labels.count)
        candidates.append(
            TubeCandidate(
                track_id=tid,
                label=main_label,
                roi=roi,
                motion_energy=energy,
                hit_count=len(objs),
                last_actor_box=objs[-1].xyxy,
                is_full_frame=False,
            )
        )

    # Priorita' agli attori che si muovono (e leggero bonus a person rispetto ad auto ferme)
    candidates.sort(
        key=lambda c: c.motion_energy * (1.25 if c.label == "person" else 1.0) + 0.05 * c.hit_count,
        reverse=True,
    )
    selected = candidates[:max_actors]

    if not selected:
        m_roi = compute_motion_roi(frames_rgb)
        selected.append(
            TubeCandidate(
                track_id=None,
                label="motion_roi",
                roi=m_roi,
                motion_energy=compute_roi_motion_energy(frames_rgb, m_roi),
                hit_count=0,
                last_actor_box=None,
                is_full_frame=(m_roi == (0, 0, w, h)),
            )
        )
    elif include_full_frame:
        selected.append(
            TubeCandidate(
                track_id=None,
                label="full_frame",
                roi=(0, 0, w, h),
                motion_energy=compute_roi_motion_energy(frames_rgb, (0, 0, w, h)),
                hit_count=len(frames_rgb),
                last_actor_box=None,
                is_full_frame=True,
            )
        )
    return selected


def _predict_tubes_batch(
    model: torch.nn.Module,
    clips_rgb: list[list[np.ndarray]],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
) -> list[float]:
    """Esegue un singolo mini-batch forward causale su tutti i tubi candidati del chunk."""
    tensors = []
    for clip in clips_rgb:
        arr = np.stack(clip, axis=0)  # (T, H, W, 3)
        t = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous().float().div_(255.0)
        t = (t - mean_t) / std_t
        tensors.append(t)
    batch = torch.stack(tensors, dim=0).to(device, non_blocking=(device.type == "cuda"))
    use_amp = device.type == "cuda"
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        logits = model(batch).reshape(-1)
        probs = torch.sigmoid(logits).detach().cpu().tolist()
    return [float(p) for p in probs]


def analyze_video_tube_streaming(
    video_path: Path,
    model: torch.nn.Module,
    meta: dict[str, Any],
    detector: ActorDetectorTracker,
    device: torch.device,
    postprocessor: OnlineDumpingPostprocessor,
    max_actors: int = 4,
    tube_scale: float = 2.4,
    include_full_frame: bool = True,
    stride_sec: float | None = None,
    verbose: bool = False,
    frame_callback: Callable[
        [
            np.ndarray,
            float,
            list[TrackedObject],
            TubeChunkDecision | None,
            tuple[int, int, int, int] | None,
            OnlineDumpingPostprocessor,
        ],
        None,
    ]
    | None = None,
) -> tuple[int | None, list[TubeChunkDecision], tuple[int, int, int, int] | None]:
    """Inferenza causale streaming Actor-Centric Crop-Tube (YOLO + ByteTrack + 1 Action Model)."""
    postprocessor.reset()
    detector.reset()

    cfg = meta.get("config", {})
    clip_len = int(cfg.get("clip_len", config.CLIP_LEN))
    target_fps = float(cfg.get("target_fps", config.TARGET_FPS))
    img_size = int(cfg.get("img_size", meta.get("img_size", 224)))
    eff_stride = float(stride_sec if stride_sec is not None else cfg.get("stride_sec", config.STRIDE_SEC))
    stride_steps = max(1, int(round(eff_stride * target_fps)))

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
    tracks_buffer: deque[list[TrackedObject]] = deque(maxlen=clip_len)
    time_buffer: deque[float] = deque(maxlen=clip_len)

    decisions: list[TubeChunkDecision] = []
    last_tube_dec: TubeChunkDecision | None = None
    locked_waste_box: tuple[int, int, int, int] | None = None
    last_tracks: list[TrackedObject] = []

    next_sample_t = 0.0
    samples_since_eval = 0
    last_timestamp = 0.0
    frame_idx = 0
    need_every_frame = frame_callback is not None

    def _eval_chunk(
        frames: list[np.ndarray],
        tracks_list: list[list[TrackedObject]],
        t_start: float,
        t_end: float,
        suffix: str = "",
    ) -> TubeChunkDecision:
        nonlocal locked_waste_box
        tubes = build_chunk_tubes(
            frames_rgb=frames,
            tracks_per_frame=tracks_list,
            max_actors=max_actors,
            scale=tube_scale,
            include_full_frame=include_full_frame,
        )
        clips = [crop_clip_to_roi(frames, c.roi, img_size=img_size) for c in tubes]
        probs = _predict_tubes_batch(model, clips, mean_t, std_t, device)
        paired = list(zip(tubes, probs))
        win_tube, max_prob = max(paired, key=lambda item: item[1])

        dec = postprocessor.update(max_prob, t_start=t_start, t_end=t_end)
        waste_box = None
        if dec.triggered_here and win_tube is not None:
            waste_box = localize_dropped_object_in_roi(
                frames, win_tube.roi, actor_final_box=win_tube.last_actor_box
            )
            if waste_box is not None and locked_waste_box is None:
                locked_waste_box = waste_box

        tdec = TubeChunkDecision(
            decision=dec,
            winning_tube=win_tube,
            tube_probs=paired,
            waste_box=waste_box,
        )
        if verbose:
            who = f"{win_tube.label}#{win_tube.track_id}" if win_tube.track_id is not None else win_tube.label
            flag = f" >>> SCATTA ONSET={dec.onset}s ({who})" if dec.triggered_here else ""
            print(
                f"  [{video_path.stem}] chunk#{dec.chunk_idx:02d} [{t_start:5.2f}s -> {t_end:5.2f}s] "
                f"max_p={max_prob:.3f} tubes={len(tubes)} top={who}{suffix}{flag}"
            )
        return tdec

    try:
        while True:
            if need_every_frame:
                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None:
                    break
            else:
                if not cap.grab():
                    break
                frame_bgr = None

            timestamp_sec = frame_idx / fps
            last_timestamp = timestamp_sec
            frame_idx += 1

            ran_yolo = False
            while timestamp_sec + 1e-6 >= next_sample_t:
                if frame_bgr is None:
                    ok, frame_bgr = cap.retrieve()
                    if not ok or frame_bgr is None:
                        break
                if not ran_yolo:
                    last_tracks = detector.update(frame_bgr)
                    ran_yolo = True

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_buffer.append(rgb)
                tracks_buffer.append(last_tracks)
                time_buffer.append(timestamp_sec)
                samples_since_eval += 1
                next_sample_t += 1.0 / target_fps

                if len(time_buffer) == clip_len and samples_since_eval >= stride_steps:
                    t_start = time_buffer[0]
                    t_end = max(t_start + clip_len / target_fps, timestamp_sec)
                    last_tube_dec = _eval_chunk(
                        list(frame_buffer), list(tracks_buffer), t_start, t_end
                    )
                    decisions.append(last_tube_dec)
                    samples_since_eval = 0

            if frame_callback is not None:
                assert frame_bgr is not None
                frame_callback(
                    frame_bgr,
                    timestamp_sec,
                    last_tracks,
                    last_tube_dec,
                    locked_waste_box,
                    postprocessor,
                )
    finally:
        cap.release()

    # Fallback a fine video per video corti o coda finale
    if postprocessor.onset is None and len(time_buffer) > 0:
        if len(decisions) == 0 or samples_since_eval >= max(1, clip_len // 3):
            padded_frames = list(frame_buffer)
            padded_tracks = list(tracks_buffer)
            while len(padded_frames) < clip_len:
                padded_frames.append(padded_frames[-1])
                padded_tracks.append(padded_tracks[-1])
            tdec = _eval_chunk(
                padded_frames,
                padded_tracks,
                t_start=time_buffer[0],
                t_end=last_timestamp,
                suffix=" [tail]",
            )
            decisions.append(tdec)

    return postprocessor.onset, decisions, locked_waste_box
