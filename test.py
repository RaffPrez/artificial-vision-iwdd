"""Inferenza causale streaming per MIVIA-IWDD-500 (Fase 3 + gating opzionale Fase 4).

Uso ufficiale:
    python test.py --videos dataset/val/videos --results results_v1
"""

from __future__ import annotations

import argparse
import math
from collections import deque
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

import config
from src.detector_tracker import ActorDetectorTracker, TrackedObject
from src.model import load_checkpoint
from src.postprocess import ChunkDecision, OnlineDumpingPostprocessor


def resolve_action_weights(weights_arg: str | Path | None) -> Path:
    """Trova il checkpoint del modello action in weights/ (senza scaricare nulla)."""
    if weights_arg is not None:
        p = Path(weights_arg)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint non trovato: {p}")
        return p

    preferred = config.WEIGHTS_DIR / "r2plus1d_v1.pt"
    if preferred.is_file():
        return preferred

    candidates = sorted(
        p for p in config.WEIGHTS_DIR.glob("*.pt") if not p.name.lower().startswith("yolo")
    )
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        f"Nessun file pesi action (.pt) trovato in {config.WEIGHTS_DIR}. "
        "Copia i pesi da Colab o passa --weights <percorso.pt>."
    )


def _clip_to_tensor(
    frames_rgb: list[np.ndarray],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Converte 16 frame RGB uint8 in tensore (1, 3, 16, H, W) normalizzato."""
    arr = np.stack(frames_rgb, axis=0)  # (T, H, W, 3)
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous().float().div_(255.0)
    tensor = (tensor - mean_t) / std_t
    return tensor.unsqueeze(0).to(device, non_blocking=(device.type == "cuda"))


def _predict_chunk_prob(
    model: torch.nn.Module,
    frames_rgb: list[np.ndarray],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
) -> float:
    """Esegue un forward causale singolo sul chunk di 16 frame."""
    x = _clip_to_tensor(frames_rgb, mean_t, std_t, device)
    use_amp = device.type == "cuda"
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        logit = model(x)
        prob = torch.sigmoid(logit).reshape(-1)[0].item()
    return float(prob)


def analyze_video_streaming(
    video_path: Path,
    model: torch.nn.Module | None,
    meta: dict[str, Any] | None,
    device: torch.device,
    postprocessor: OnlineDumpingPostprocessor,
    detector: ActorDetectorTracker | None = None,
    yolo_every_frame: bool = False,
    stride_sec: float | None = None,
    verbose: bool = False,
    frame_callback: Callable[
        [np.ndarray, float, list[TrackedObject], ChunkDecision | None, OnlineDumpingPostprocessor],
        None,
    ]
    | None = None,
    chunk_predictor: Callable[
        [torch.nn.Module, list[np.ndarray], torch.Tensor, torch.Tensor, torch.device],
        float,
    ]
    | None = None,
) -> tuple[int | None, list[ChunkDecision]]:
    """Elabora un video frame-by-frame in streaming (RAM e VRAM costanti)."""
    postprocessor.reset()
    if detector is not None:
        detector.reset()

    cfg = (meta or {}).get("config", {})
    clip_len = int(cfg.get("clip_len", config.CLIP_LEN))
    target_fps = float(cfg.get("target_fps", config.TARGET_FPS))
    img_size = int(cfg.get("img_size", (meta or {}).get("img_size", config.IMG_SIZE)))
    eff_stride_sec = float(stride_sec if stride_sec is not None else cfg.get("stride_sec", config.STRIDE_SEC))
    stride_steps = max(1, int(round(eff_stride_sec * target_fps)))

    mean = (meta or {}).get("mean", cfg.get("mean", config.MEAN))
    std = (meta or {}).get("std", cfg.get("std", config.STD))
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
    decisions: list[ChunkDecision] = []

    next_sample_t = 0.0
    samples_since_eval = 0
    chunk_has_actor = False
    last_decision: ChunkDecision | None = None
    last_tracks: list[TrackedObject] = []
    last_timestamp = 0.0
    frame_idx = 0

    need_every_frame = yolo_every_frame or (frame_callback is not None)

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

            tracks_now: list[TrackedObject] = []
            ran_yolo_this_frame = False
            if detector is not None and yolo_every_frame:
                assert frame_bgr is not None
                tracks_now = detector.update(frame_bgr)
                last_tracks = tracks_now
                ran_yolo_this_frame = True
                if any(not o.is_waste for o in tracks_now):
                    chunk_has_actor = True

            # Campiona al passo temporale TARGET_FPS gestendo video da 6 a 60 fps
            while timestamp_sec + 1e-6 >= next_sample_t:
                if frame_bgr is None:
                    ok, frame_bgr = cap.retrieve()
                    if not ok or frame_bgr is None:
                        break
                if detector is not None and not ran_yolo_this_frame:
                    tracks_now = detector.update(frame_bgr)
                    last_tracks = tracks_now
                    ran_yolo_this_frame = True
                    if any(not o.is_waste for o in tracks_now):
                        chunk_has_actor = True

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                rgb_resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
                frame_buffer.append(rgb_resized)
                time_buffer.append(timestamp_sec)
                samples_since_eval += 1
                next_sample_t += 1.0 / target_fps

                if len(frame_buffer) == clip_len and samples_since_eval >= stride_steps:
                    t_start = time_buffer[0]
                    t_end = max(t_start + clip_len / target_fps, timestamp_sec)
                    if model is not None:
                        pred_fn = chunk_predictor or _predict_chunk_prob
                        prob = pred_fn(model, list(frame_buffer), mean_t, std_t, device)
                        actor_flag = chunk_has_actor if detector is not None else None
                        decision = postprocessor.update(
                            prob, t_start=t_start, t_end=t_end, actor_present=actor_flag
                        )
                        decisions.append(decision)
                        last_decision = decision
                        if verbose:
                            _print_chunk_log(video_path.stem, decision)
                    samples_since_eval = 0
                    chunk_has_actor = False

            if frame_callback is not None:
                assert frame_bgr is not None
                frame_callback(
                    frame_bgr,
                    timestamp_sec,
                    last_tracks if detector is not None else [],
                    last_decision,
                    postprocessor,
                )
    finally:
        cap.release()

    # Fallback a fine video: per video corti (< CLIP_SEC) o coda finale se non ha ancora scattato
    if model is not None and postprocessor.onset is None and len(frame_buffer) > 0:
        if len(decisions) == 0 or samples_since_eval >= max(1, clip_len // 3):
            padded = list(frame_buffer)
            while len(padded) < clip_len:
                padded.append(padded[-1])
            t_start = time_buffer[0]
            t_end = last_timestamp
            pred_fn = chunk_predictor or _predict_chunk_prob
            prob = pred_fn(model, padded, mean_t, std_t, device)
            actor_flag = chunk_has_actor if detector is not None else None
            decision = postprocessor.update(
                prob, t_start=t_start, t_end=t_end, actor_present=actor_flag
            )
            decisions.append(decision)
            if verbose:
                _print_chunk_log(video_path.stem, decision, suffix=" [tail]")

    return postprocessor.onset, decisions


def _print_chunk_log(stem: str, d: ChunkDecision, suffix: str = "") -> None:
    actor_str = "-" if d.actor_present is None else ("SI" if d.actor_present else "NO")
    flag = f" >>> SCATTA ONSET={d.onset}s" if d.triggered_here else ""
    print(
        f"  [{stem}] chunk#{d.chunk_idx:02d} [{d.t_start:5.2f}s -> {d.t_end:5.2f}s] "
        f"raw={d.raw_prob:.3f} smooth={d.smoothed_prob:.3f} attori={actor_str}{suffix}{flag}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test/Inferenza streaming MIVIA-IWDD-500")
    parser.add_argument("--videos", type=str, default="FOO_TEST/foo_videos", help="Cartella video")
    parser.add_argument("--results", type=str, default="FOO_TEST/foo_results", help="Cartella output .txt")
    parser.add_argument("--weights", type=str, default=None, help="Checkpoint action (.pt)")
    parser.add_argument("--threshold", type=float, default=config.THRESHOLD)
    parser.add_argument("--persistence", type=int, default=config.PERSISTENCE_K)
    parser.add_argument("--smooth-prev", action="store_true", default=config.SMOOTH_PREV)
    parser.add_argument("--stride-sec", type=float, default=None)
    parser.add_argument("--use-yolo", action="store_true", help="Abilita gating YOLO + ByteTrack")
    parser.add_argument("--yolo-world", action="store_true", help="Usa YOLO-World (attori + rifiuti)")
    parser.add_argument("--yolo-weights", type=str, default=None, help="Pesi YOLO locali")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml")
    parser.add_argument("--verbose", action="store_true", help="Stampa punteggi chunk per chunk")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    videos_dir = Path(args.videos)
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = resolve_action_weights(args.weights)
    model, meta = load_checkpoint(weights_path, device=device)

    detector = None
    if args.use_yolo:
        detector = ActorDetectorTracker(
            weights=args.yolo_weights,
            tracker=args.tracker,
            device="0" if device.type == "cuda" else "cpu",
            yolo_world=args.yolo_world,
        )

    postprocessor = OnlineDumpingPostprocessor(
        threshold=args.threshold,
        persistence_k=args.persistence,
        smooth_prev=args.smooth_prev,
        onset_rule=config.ONSET_RULE,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    video_files = sorted(
        p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"
    )
    for video_path in video_files:
        onset, _ = analyze_video_streaming(
            video_path=video_path,
            model=model,
            meta=meta,
            device=device,
            postprocessor=postprocessor,
            detector=detector,
            yolo_every_frame=False,
            stride_sec=args.stride_sec,
            verbose=args.verbose,
        )
        out_txt = results_dir / f"{video_path.stem}.txt"
        with out_txt.open("w", encoding="utf-8") as f:
            if onset is not None:
                f.write(str(onset))
        if args.verbose:
            print(f"=> {video_path.name}: scritto {out_txt.name} = {onset!r}")

    if device.type == "cuda":
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"Peak GPU VRAM: {peak_gib:.4f} GiB")


if __name__ == "__main__":
    main()
