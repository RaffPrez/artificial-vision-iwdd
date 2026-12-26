"""Inferenza causale streaming per MIVIA-IWDD-500 (Fase 3 + gating opzionale Fase 4).

Uso ufficiale (attiva automaticamente il campione E30-lstr-mil-d48-065: F1=0.8283,
D=1.610s, 1.158 GiB VRAM, zero flag extra quando tutti e tre i checkpoint sono in `weights/`;
fallback automatico a E19 F1=0.8000 @0.50 se `weights/lstr_mil_d48_e19.pt` manca):
    python test.py --videos dataset/val/videos --results results_e30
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
from src.model import MODEL_REGISTRY, extract_features_and_logit, load_checkpoint, logits_to_dump_prob
from src.oad_head import CausalLSTRHead, load_oad_checkpoint
from src.postprocess import ChunkDecision, OnlineDumpingPostprocessor
from src.tta_zoom import (
    combine_tta_zoom_prob,
    compute_chunk_luma_chroma,
    is_low_light_or_ir_chunk,
    predict_chunk_tta_zoom,
    predict_chunk_tta_zoom_with_feature,
)


CHAMPION_E19_WEIGHTS = (
    "vjepa2_vitl_ssv2_v4_full.pt",
    "videomae_base_ssv2_v4_llrd_full.pt",
)
CHAMPION_E30_OAD_HEAD = "lstr_mil_d48_e19.pt"
CHAMPION_E30_THRESHOLD = 0.65


def resolve_action_weights(weights_arg: str | Path | None) -> Path:
    """Trova il checkpoint del modello action in weights/ (senza scaricare nulla)."""
    if weights_arg is not None:
        p = Path(weights_arg)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint non trovato: {p}")
        return p

    for name in (
        "vjepa2_vitl_ssv2_v4_full.pt",
        "videomae_base_ssv2_v4_llrd_full.pt",
        "s3d_v2.pt",
        "r2plus1d_v2.pt",
        "r2plus1d_v1.pt",
    ):
        preferred = config.WEIGHTS_DIR / name
        if preferred.is_file():
            return preferred

    candidates = sorted(
        p
        for p in config.WEIGHTS_DIR.glob("*.pt")
        if not p.name.lower().startswith("yolo") and not p.name.lower().startswith("lstr")
    )
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        f"Nessun file pesi action (.pt) trovato in {config.WEIGHTS_DIR}. "
        "Copia i pesi da Colab o passa --weights <percorso.pt>."
    )


def resolve_action_weights_list(
    weights_arg: list[str] | str | Path | None,
) -> list[Path]:
    """Risolve uno o piu' checkpoint action (auto-rileva il campione E19 se entrambi presenti)."""
    if weights_arg is None or (isinstance(weights_arg, list) and len(weights_arg) == 0):
        champ = [config.WEIGHTS_DIR / name for name in CHAMPION_E19_WEIGHTS]
        if all(p.is_file() for p in champ):
            return champ
        return [resolve_action_weights(None)]
    if isinstance(weights_arg, (str, Path)):
        return [resolve_action_weights(weights_arg)]
    return [resolve_action_weights(w) for w in weights_arg]


def resolve_default_inference_config(
    args: argparse.Namespace,
    weights_paths: list[Path],
) -> tuple[float, bool, bool]:
    """Restituisce `(tta_zoom_weight, tta_zoom_only_first, use_fp16)` rispettando il default E19."""
    is_champion_default = (
        args.weights is None
        and len(weights_paths) == 2
        and tuple(p.name for p in weights_paths) == CHAMPION_E19_WEIGHTS
    )
    if is_champion_default:
        tta_zoom_weight = 0.25 if args.tta_zoom_weight is None else float(args.tta_zoom_weight)
        tta_zoom_only_first = True if args.tta_zoom_weight is None else bool(args.tta_zoom_only_first)
        use_fp16 = not bool(getattr(args, "no_fp16", False))
        return tta_zoom_weight, tta_zoom_only_first, use_fp16

    tta_zoom_weight = 0.0 if args.tta_zoom_weight is None else float(args.tta_zoom_weight)
    tta_zoom_only_first = bool(args.tta_zoom_only_first)
    use_fp16 = bool(args.fp16)
    return tta_zoom_weight, tta_zoom_only_first, use_fp16


def resolve_default_oad_and_threshold(
    args: argparse.Namespace,
    weights_paths: list[Path],
) -> tuple[Path | None, float, float]:
    """Restituisce ``(oad_head_path, oad_blend, threshold)`` attivando E30 di default se disponibile."""
    is_e19_pair = (
        args.weights is None
        and len(weights_paths) == 2
        and tuple(p.name for p in weights_paths) == CHAMPION_E19_WEIGHTS
    )
    no_oad = bool(getattr(args, "no_oad", False))
    default_oad_fp = config.WEIGHTS_DIR / CHAMPION_E30_OAD_HEAD

    if args.oad_head is not None:
        oad_path = Path(args.oad_head)
        thr = float(config.THRESHOLD) if args.threshold is None else float(args.threshold)
        return oad_path, float(args.oad_blend), thr
    if is_e19_pair and not no_oad and default_oad_fp.is_file():
        thr = CHAMPION_E30_THRESHOLD if args.threshold is None else float(args.threshold)
        return default_oad_fp, float(args.oad_blend), thr

    thr = float(config.THRESHOLD) if args.threshold is None else float(args.threshold)
    return None, float(args.oad_blend), thr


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
    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.is_floating_point() and x.dtype != first_param.dtype:
        x = x.to(dtype=first_param.dtype)
    use_amp = device.type == "cuda"
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        if hasattr(model, "forward_stream_chunk"):
            logit = model.forward_stream_chunk(x)
        else:
            logit = model(x)
        prob = logits_to_dump_prob(logit)[0].item()
    return float(prob)


def _prob_to_logit(p: float, eps: float = 1e-6) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return float(math.log(pc / (1.0 - pc)))


def _predict_chunk_prob_and_feature(
    model: torch.nn.Module,
    model_name: str | None,
    frames_rgb: list[np.ndarray],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
) -> tuple[float, torch.Tensor]:
    """Esegue un forward causale singolo restituendo ``(prob, feat_full)``."""
    x = _clip_to_tensor(frames_rgb, mean_t, std_t, device)
    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.is_floating_point() and x.dtype != first_param.dtype:
        x = x.to(dtype=first_param.dtype)
    use_amp = device.type == "cuda"
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        if model_name and model_name in MODEL_REGISTRY:
            feat, logit = extract_features_and_logit(model, model_name, x)
        elif hasattr(model, "extract_features") and hasattr(model, "head"):
            feat = model.extract_features(x)
            logit = model.head(feat)
        else:
            raise ValueError(f"Impossibile estrarre feature per modello '{model_name}'.")
        prob = logits_to_dump_prob(logit)[0].item()
    return float(prob), feat[0].detach().to(dtype=torch.float32)


def _apply_temperature(prob: float, temp: float) -> float:
    """Applica temperature scaling su una probabilita' scalare in [0, 1]."""
    t = max(1e-3, float(temp))
    if abs(t - 1.0) <= 1e-6:
        return float(prob)
    p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
    z = math.log(p / (1.0 - p)) / t
    if z >= 0.0:
        return float(1.0 / (1.0 + math.exp(-z)))
    ez = math.exp(z)
    return float(ez / (1.0 + ez))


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
    ensemble: list[tuple[torch.nn.Module, dict[str, Any], float]] | None = None,
    tta_zoom_weight: float = 0.0,
    tta_zoom_only_first: bool = False,
    zoom_frac: float = 0.55,
    zoom_gate: float = 8.0,
    luma_gate: float = 0.0,
    chroma_gate: float = 0.0,
    night_skip_tta: bool = False,
    tta_zoom_boost: bool = False,
    model_temps: Sequence[float] | None = None,
    oad_head: CausalLSTRHead | None = None,
    oad_blend: float = 1.0,
) -> tuple[int | None, list[ChunkDecision]]:
    """Elabora un video frame-by-frame in streaming (singolo modello o ensemble, RAM/VRAM costanti)."""
    postprocessor.reset()
    if detector is not None:
        detector.reset()

    if ensemble:
        primary_meta = ensemble[0][1] or {}
    else:
        primary_meta = meta or {}

    cfg = primary_meta.get("config", {})
    clip_len = int(cfg.get("clip_len", config.CLIP_LEN))
    target_fps = float(cfg.get("target_fps", config.TARGET_FPS))
    eff_stride_sec = float(stride_sec if stride_sec is not None else cfg.get("stride_sec", config.STRIDE_SEC))
    stride_steps = max(1, int(round(eff_stride_sec * target_fps)))

    # Prepara lista di specifiche (modello, model_name, img_size, mean_t, std_t, peso_voto)
    specs: list[tuple[torch.nn.Module, str | None, int, torch.Tensor, torch.Tensor, float]] = []
    if ensemble:
        total_w = sum(max(0.0, float(w)) for _, _, w in ensemble) or 1.0
        for m, m_meta, w in ensemble:
            m_cfg = (m_meta or {}).get("config", {})
            m_name = (m_meta or {}).get("model_name")
            sz = int(m_cfg.get("img_size", (m_meta or {}).get("img_size", config.IMG_SIZE)))
            m_mean = (m_meta or {}).get("mean", m_cfg.get("mean", config.MEAN))
            m_std = (m_meta or {}).get("std", m_cfg.get("std", config.STD))
            specs.append(
                (
                    m,
                    str(m_name) if m_name is not None else None,
                    sz,
                    torch.tensor(m_mean, dtype=torch.float32).view(3, 1, 1, 1),
                    torch.tensor(m_std, dtype=torch.float32).view(3, 1, 1, 1),
                    float(w) / total_w,
                )
            )
    elif model is not None:
        m_name = primary_meta.get("model_name")
        sz = int(cfg.get("img_size", primary_meta.get("img_size", config.IMG_SIZE)))
        mean = primary_meta.get("mean", cfg.get("mean", config.MEAN))
        std = primary_meta.get("std", cfg.get("std", config.STD))
        specs.append(
            (
                model,
                str(m_name) if m_name is not None else None,
                sz,
                torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1),
                torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1),
                1.0,
            )
        )

    if oad_head is not None:
        if len(specs) != 2:
            raise ValueError(f"oad_head richiede esattamente 2 modelli in ensemble, trovati {len(specs)}.")
        if not (0.0 <= float(oad_blend) <= 1.0):
            raise ValueError(f"oad_blend deve essere in [0, 1], ricevuto {oad_blend}.")
        oad_state: dict[str, Any] | None = oad_head.init_state()
        oad_device = next(oad_head.parameters()).device
    else:
        oad_state = None
        oad_device = device

    if model_temps is None:
        temps = [1.0] * len(specs)
    elif len(model_temps) == 1:
        temps = [float(model_temps[0])] * len(specs)
    elif len(model_temps) == len(specs):
        temps = [float(t) for t in model_temps]
    else:
        raise ValueError(
            f"model_temps ({len(model_temps)}) deve avere lunghezza 1 o pari al numero di modelli ({len(specs)})."
        )

    for m, _, _, _, _, _ in specs:
        if hasattr(m, "reset_stream"):
            m.reset_stream()

    unique_sizes = sorted({sz for _, _, sz, _, _, _ in specs}) or [config.IMG_SIZE]
    frame_buffers: dict[int, deque[np.ndarray]] = {
        sz: deque(maxlen=clip_len) for sz in unique_sizes
    }
    use_tta_zoom = float(tta_zoom_weight) > 0.0 or bool(tta_zoom_boost)
    orig_buffer: deque[np.ndarray] = deque(maxlen=clip_len)
    time_buffer: deque[float] = deque(maxlen=clip_len)
    decisions: list[ChunkDecision] = []

    def _score_buffers(pad_short: bool = False) -> float:
        nonlocal oad_state
        pred_fn = chunk_predictor or _predict_chunk_prob
        prob_list: list[float] = []
        feat_list: list[torch.Tensor] = []
        for idx, (m, m_name, sz, m_mean_t, m_std_t, _weight) in enumerate(specs):
            if use_tta_zoom and chunk_predictor is None and (not tta_zoom_only_first or idx == 0):
                orig_frames = list(orig_buffer)
                if pad_short:
                    while len(orig_frames) < clip_len:
                        orig_frames.append(orig_frames[-1])
                mean_luma: float | None = None
                mean_chroma: float | None = None
                is_dark_ir = False
                if float(luma_gate) > 0.0 or float(chroma_gate) > 0.0:
                    mean_luma, mean_chroma = compute_chunk_luma_chroma(orig_frames)
                    is_dark_ir = is_low_light_or_ir_chunk(
                        mean_luma,
                        mean_chroma,
                        luma_gate=luma_gate,
                        chroma_gate=chroma_gate,
                    )
                if not (is_dark_ir and night_skip_tta):
                    if oad_head is not None:
                        pf, pfl, pz, peak, feat_full = predict_chunk_tta_zoom_with_feature(
                            m,
                            orig_frames,
                            img_size=sz,
                            mean_t=m_mean_t,
                            std_t=m_std_t,
                            device=device,
                            zoom_frac=zoom_frac,
                            skip_zoom=is_dark_ir,
                            model_name=m_name,
                        )
                        feat_list.append(feat_full)
                    else:
                        pf, pfl, pz, peak = predict_chunk_tta_zoom(
                            m,
                            orig_frames,
                            img_size=sz,
                            mean_t=m_mean_t,
                            std_t=m_std_t,
                            device=device,
                            zoom_frac=zoom_frac,
                            skip_zoom=is_dark_ir,
                        )
                    prob = combine_tta_zoom_prob(
                        pf,
                        pfl,
                        pz,
                        peak,
                        zoom_weight=tta_zoom_weight,
                        zoom_gate=zoom_gate,
                        mean_luma=mean_luma,
                        luma_gate=luma_gate,
                        mean_chroma=mean_chroma,
                        chroma_gate=chroma_gate,
                        night_skip_tta=night_skip_tta,
                        zoom_boost=tta_zoom_boost,
                    )
                    prob_list.append(_apply_temperature(prob, temps[idx]))
                    continue
            frames = list(frame_buffers[sz])
            if pad_short:
                while len(frames) < clip_len:
                    frames.append(frames[-1])
            if oad_head is not None and chunk_predictor is None:
                prob_raw, feat_full = _predict_chunk_prob_and_feature(
                    m, m_name, frames, m_mean_t, m_std_t, device
                )
                feat_list.append(feat_full)
                prob_list.append(_apply_temperature(prob_raw, temps[idx]))
            else:
                prob_list.append(
                    _apply_temperature(pred_fn(m, frames, m_mean_t, m_std_t, device), temps[idx])
                )

        p_base = float(sum(w * p for (_, _, _, _, _, w), p in zip(specs, prob_list)))
        if oad_head is not None:
            fa = feat_list[0].to(device=oad_device, dtype=torch.float32).reshape(1, -1)
            fb = feat_list[1].to(device=oad_device, dtype=torch.float32).reshape(1, -1)
            za = torch.tensor([_prob_to_logit(prob_list[0])], device=oad_device, dtype=torch.float32)
            zb = torch.tensor([_prob_to_logit(prob_list[1])], device=oad_device, dtype=torch.float32)
            with torch.inference_mode():
                z_oad, oad_state = oad_head.step(fa, fb, za, zb, oad_state)
            p_oad = float(torch.sigmoid(z_oad)[0].item())
            alpha = float(oad_blend)
            return float(alpha * p_oad + (1.0 - alpha) * p_base)
        return p_base

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or math.isnan(fps):
        fps = 30.0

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
                if use_tta_zoom:
                    orig_buffer.append(rgb)
                for sz in unique_sizes:
                    rgb_resized = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_AREA)
                    frame_buffers[sz].append(rgb_resized)
                time_buffer.append(timestamp_sec)
                samples_since_eval += 1
                next_sample_t += 1.0 / target_fps

                if len(time_buffer) == clip_len and samples_since_eval >= stride_steps:
                    t_start = time_buffer[0]
                    t_end = max(t_start + clip_len / target_fps, timestamp_sec)
                    if specs:
                        prob = _score_buffers(pad_short=False)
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
    if specs and postprocessor.onset is None and len(time_buffer) > 0:
        if len(decisions) == 0 or samples_since_eval >= max(1, clip_len // 3):
            t_start = time_buffer[0]
            t_end = last_timestamp
            prob = _score_buffers(pad_short=True)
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
    parser.add_argument(
        "--weights",
        type=str,
        nargs="+",
        default=None,
        help="Uno o piu' checkpoint action (.pt); con piu' file attiva l'ensemble",
    )
    parser.add_argument(
        "--ensemble-weights",
        type=float,
        nargs="+",
        default=None,
        help="Pesi di voto per l'ensemble (stessa lunghezza di --weights, default uguali)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Soglia di decisione (default 0.65 con campione E30 auto-rilevato, altrimenti 0.50)",
    )
    parser.add_argument("--persistence", type=int, default=config.PERSISTENCE_K)
    parser.add_argument("--smooth-prev", action="store_true", default=config.SMOOTH_PREV)
    parser.add_argument("--stride-sec", type=float, default=None)
    parser.add_argument(
        "--onset-rule",
        type=str,
        default=config.ONSET_RULE,
        choices=["floor_end_of_detecting_chunk", "floor_end_of_first_chunk_in_streak", "round_end", "mid"],
        help="Con chunk sovrapposti + persistenza usare floor_end_of_first_chunk_in_streak",
    )
    parser.add_argument("--use-yolo", action="store_true", help="Abilita gating YOLO + ByteTrack")
    parser.add_argument("--yolo-world", action="store_true", help="Usa YOLO-World (attori + rifiuti)")
    parser.add_argument("--yolo-weights", type=str, default=None, help="Pesi YOLO locali")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml")
    parser.add_argument(
        "--tta-zoom-weight",
        type=float,
        default=None,
        help="Peso Motion-Zoom 2x + Causal Flip-TTA (default 0.25 con campione E19 auto-rilevato, altrimenti 0.0)",
    )
    parser.add_argument(
        "--tta-zoom-boost",
        action="store_true",
        help="Usa TTA+Z(boost): max(p_tta, 0.5*p_tta + 0.5*p_zoom) su motion >= zoom_gate",
    )
    parser.add_argument(
        "--tta-zoom-only-first",
        action="store_true",
        help="Applica Flip-TTA + Motion-Zoom solo al primo modello di --weights",
    )
    parser.add_argument("--zoom-frac", type=float, default=0.55)
    parser.add_argument("--zoom-gate", type=float, default=8.0)
    parser.add_argument(
        "--luma-gate",
        type=float,
        default=0.0,
        help="Soglia luminanza media [0-255] sotto cui disabilitare Motion-Zoom 2x (0=off, es. 65)",
    )
    parser.add_argument(
        "--chroma-gate",
        type=float,
        default=0.0,
        help="Soglia croma medio [0-255] sotto cui disabilitare Motion-Zoom 2x su camere IR/B&N (0=off, es. 3.0)",
    )
    parser.add_argument(
        "--night-skip-tta",
        action="store_true",
        help="Con --luma-gate/--chroma-gate, sui chunk bui/IR usa p_full puro invece di Flip-TTA",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Carica i checkpoint in float16 su CUDA per dimezzare la VRAM di inferenza (es. V-JEPA 2)",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Forza FP32 anche con il campione E19 di default",
    )
    parser.add_argument(
        "--temps",
        type=float,
        nargs="+",
        default=None,
        help="Temperature scaling per modello in --weights (es. 0.91 0.97; default 1.0)",
    )
    parser.add_argument(
        "--oad-head",
        type=str,
        default=None,
        help="Checkpoint offline CausalLSTRHead (.pt) per OAD causale su coppia E19",
    )
    parser.add_argument(
        "--oad-blend",
        type=float,
        default=1.0,
        help="Peso blend OAD [0..1] (1.0=OAD puro, 0.5=50/50 E19+OAD)",
    )
    parser.add_argument(
        "--no-oad",
        action="store_true",
        help="Disabilita l'auto-attivazione della testa OAD E30 per usare E19 puro @0.50",
    )
    parser.add_argument("--verbose", action="store_true", help="Stampa punteggi chunk per chunk")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    videos_dir = Path(args.videos)
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    weights_paths = resolve_action_weights_list(args.weights)
    tta_zoom_weight, tta_zoom_only_first, use_fp16 = resolve_default_inference_config(args, weights_paths)
    oad_head_path, oad_blend, eff_threshold = resolve_default_oad_and_threshold(args, weights_paths)
    if args.ensemble_weights is not None:
        if len(args.ensemble_weights) != len(weights_paths):
            raise ValueError(
                f"--ensemble-weights ({len(args.ensemble_weights)}) deve avere la stessa lunghezza di --weights ({len(weights_paths)})."
            )
        ens_weights = [float(w) for w in args.ensemble_weights]
    else:
        ens_weights = [1.0] * len(weights_paths)

    if args.temps is not None and len(args.temps) not in (1, len(weights_paths)):
        raise ValueError(
            f"--temps ({len(args.temps)}) deve avere lunghezza 1 o pari a --weights ({len(weights_paths)})."
        )

    loaded_ensemble: list[tuple[torch.nn.Module, dict[str, Any], float]] = []
    for wp, ew in zip(weights_paths, ens_weights):
        m, m_meta = load_checkpoint(wp, device=device, half=use_fp16)
        loaded_ensemble.append((m, m_meta, ew))

    model, meta = loaded_ensemble[0][0], loaded_ensemble[0][1]
    ensemble_arg = loaded_ensemble if len(loaded_ensemble) > 1 else None

    oad_head: CausalLSTRHead | None = None
    if oad_head_path is not None:
        if len(loaded_ensemble) != 2:
            raise ValueError(
                f"--oad-head richiede esattamente 2 modelli in ensemble, trovati {len(loaded_ensemble)}."
            )
        oad_head, _ = load_oad_checkpoint(oad_head_path, device=device)

    detector = None
    if args.use_yolo:
        detector = ActorDetectorTracker(
            weights=args.yolo_weights,
            tracker=args.tracker,
            device="0" if device.type == "cuda" else "cpu",
            yolo_world=args.yolo_world,
        )

    postprocessor = OnlineDumpingPostprocessor(
        threshold=eff_threshold,
        persistence_k=args.persistence,
        smooth_prev=args.smooth_prev,
        onset_rule=args.onset_rule,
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
            ensemble=ensemble_arg,
            tta_zoom_weight=tta_zoom_weight,
            tta_zoom_only_first=tta_zoom_only_first,
            zoom_frac=args.zoom_frac,
            zoom_gate=args.zoom_gate,
            luma_gate=args.luma_gate,
            chroma_gate=args.chroma_gate,
            night_skip_tta=args.night_skip_tta,
            tta_zoom_boost=args.tta_zoom_boost,
            model_temps=args.temps,
            oad_head=oad_head,
            oad_blend=oad_blend,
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
