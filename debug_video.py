"""Analisi visuale locale su singolo video: YOLO + ByteTrack + Action Model chunk-per-chunk.

Produce nella cartella di output:
1. `<video>_annotated.mp4` con bounding box, track_id, probabilita' del chunk e stato allarme.
2. `<video>.txt` con il solo intero dell'onset (ultimo secondo del chunk rilevato) o vuoto.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import config
from src.detector_tracker import AbandonedObjectDetector, ActorDetectorTracker, TrackedObject, draw_hud
from src.model import load_checkpoint
from src.oad_head import CausalLSTRHead, load_oad_checkpoint
from src.postprocess import ChunkDecision, OnlineDumpingPostprocessor
from src.tta_zoom import compute_motion_crop_and_map
from test import (
    _clip_to_tensor,
    _predict_chunk_prob,
    analyze_video_streaming,
    resolve_action_weights_list,
    resolve_default_inference_config,
    resolve_default_oad_and_threshold,
)


class VideoGradCAM:
    """Grad-CAM 3D sull'ultimo blocco convoluzionale per vedere DOVE guarda la rete."""

    def __init__(self, model: torch.nn.Module, model_name: str) -> None:
        self.model = model
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self.last_cam: np.ndarray | None = None

        if hasattr(model, "layer4"):
            target = model.layer4
        elif hasattr(model, "features"):
            target = model.features[-1]
        elif hasattr(model, "s3d") and hasattr(model.s3d, "features"):
            target = model.s3d.features[-1]
        else:
            raise ValueError(f"Grad-CAM 3D non supportato per l'architettura '{model_name}'.")

        self._h_fwd = target.register_forward_hook(self._save_acts)
        self._h_bwd = target.register_full_backward_hook(self._save_grads)

    def _save_acts(self, _mod, _inp, out) -> None:
        self._acts = out.detach()

    def _save_grads(self, _mod, _grad_in, grad_out) -> None:
        self._grads = grad_out[0].detach()

    def close(self) -> None:
        self._h_fwd.remove()
        self._h_bwd.remove()

    def __call__(
        self,
        model: torch.nn.Module,
        frames_rgb: list[np.ndarray],
        mean_t: torch.Tensor,
        std_t: torch.Tensor,
        device: torch.device,
    ) -> float:
        if model is not self.model:
            return _predict_chunk_prob(model, frames_rgb, mean_t, std_t, device)
        x = _clip_to_tensor(frames_rgb, mean_t, std_t, device)
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logit = model(x)
            score = logit.reshape(-1)[0]
            score.backward()
            prob = float(torch.sigmoid(score.detach()).item())

        if self._acts is not None and self._grads is not None:
            weights = self._grads.mean(dim=(2, 3, 4), keepdim=True)
            cam_3d = torch.relu((weights * self._acts).sum(dim=1))  # (1, T', H', W')
            cam_2d = cam_3d[0].max(dim=0).values.cpu().numpy()
            max_v = float(cam_2d.max())
            if max_v > 1e-6:
                cam_2d = cam_2d / max_v
            self.last_cam = cam_2d.astype(np.float32)
        return prob


def overlay_gradcam(
    frame_bgr: np.ndarray,
    cam_2d: np.ndarray | None,
    prob: float | None,
    threshold: float,
) -> np.ndarray:
    """Sovrappone la heatmap Grad-CAM (solo quando supera la soglia di allarme) + box del picco."""
    if cam_2d is None or prob is None or prob < threshold:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    cam_up = cv2.resize(cam_2d, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_up = np.clip(cam_up, 0.0, 1.0)

    heat = cv2.applyColorMap(np.uint8(255 * cam_up), cv2.COLORMAP_JET)
    # Trasparenza proporzionale all'attivazione e alla confidenza: lo sfondo freddo resta nitido
    strength = min(0.55, 0.25 + 0.35 * prob)
    alpha = (cam_up[..., None] ** 1.5) * strength
    out = np.uint8(np.clip(frame_bgr.astype(np.float32) * (1.0 - alpha) + heat.astype(np.float32) * alpha, 0, 255))

    if prob >= threshold:
        mask = (cam_up >= 0.60).astype(np.uint8)
        ys, xs = np.where(mask > 0)
        if len(xs) > 0:
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 255), 3)
            tag = f"ATTENZIONE RETE ({prob:.2f})"
            cv2.putText(out, tag, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
    return out


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _filter_visual_tracks(
    tracks: list[TrackedObject],
    frame_shape: tuple[int, int],
    zoom_box: tuple[int, int, int, int] | None,
    max_actors: int = 5,
    max_waste: int = 4,
) -> list[TrackedObject]:
    """Rimuove box duplicati/minuscoli e limita gli attori per un video pulito e leggibile."""
    h, w = frame_shape
    min_area = max(140.0, 0.0006 * w * h)

    def _dedup(objs: list[TrackedObject], iou_thr: float) -> list[TrackedObject]:
        kept: list[TrackedObject] = []
        for o in sorted(objs, key=lambda x: float(x.conf), reverse=True):
            area = max(0, o.xyxy[2] - o.xyxy[0]) * max(0, o.xyxy[3] - o.xyxy[1])
            if area < min_area:
                continue
            if any(_box_iou(o.xyxy, k.xyxy) >= iou_thr for k in kept):
                continue
            kept.append(o)
        return kept

    wastes = _dedup([o for o in tracks if o.is_waste], iou_thr=0.40)[:max_waste]
    actors = _dedup([o for o in tracks if not o.is_waste], iou_thr=0.50)

    def _actor_priority(o: TrackedObject) -> tuple[int, int, float]:
        in_zoom = 1 if (zoom_box is not None and _box_iou(o.xyxy, zoom_box) > 0.02) else 0
        is_person = 1 if "person" in o.label.lower() else 0
        return (in_zoom, is_person, float(o.conf))

    actors = sorted(actors, key=_actor_priority, reverse=True)[:max_actors]
    return actors + wastes


def overlay_model_vision(
    frame_bgr: np.ndarray,
    zoom_box: tuple[int, int, int, int] | None,
    motion_peak: float,
    energy_map: np.ndarray | None,
    zoom_gate: float,
    prob: float | None,
    threshold: float,
) -> np.ndarray:
    """Disegna in modo pulito l'area di visione di E30: angoli Motion-Zoom 2x + heatmap discreta."""
    if zoom_box is None:
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]
    banner_h = max(48, min(62, int(round(h * 0.065))))
    x1, y1, x2, y2 = zoom_box
    zoom_active = motion_peak >= zoom_gate
    is_alarm = prob is not None and prob >= threshold

    # Leggero oscuramento fuori dalla ROI solo quando Motion-Zoom e' attivo
    if zoom_active:
        dim = (out.astype(np.float32) * 0.84).astype(np.uint8)
        dim[y1:y2, x1:x2] = out[y1:y2, x1:x2]
        out = dim

    # Heatmap discreta solo dove c'e' movimento significativo dentro la ROI
    if zoom_active and energy_map is not None:
        emap_up = cv2.resize(energy_map, (w, h), interpolation=cv2.INTER_CUBIC)
        emap_up = np.clip(emap_up, 0.0, 1.0)
        heat = cv2.applyColorMap(np.uint8(255 * emap_up), cv2.COLORMAP_INFERNO)
        strength = 0.34 if is_alarm else 0.22
        alpha = (np.maximum(0.0, emap_up - 0.35) / 0.65)[..., None] ** 1.4 * strength
        roi_mask = np.zeros((h, w, 1), dtype=np.float32)
        roi_mask[y1:y2, x1:x2, 0] = 1.0
        alpha = alpha * roi_mask
        out = np.uint8(np.clip(out.astype(np.float32) * (1.0 - alpha) + heat.astype(np.float32) * alpha, 0, 255))

    # Cornice ad angoli pulita (non copre mai la scena ne' il banner)
    color = (50, 70, 245) if (zoom_active and is_alarm) else ((240, 200, 60) if zoom_active else (140, 145, 155))
    cl = max(16, min(36, int(round(min(x2 - x1, y2 - y1) * 0.10))))
    t = 3 if (zoom_active and is_alarm) else (2 if zoom_active else 1)
    y1_vis = max(banner_h + 2, y1)
    cv2.line(out, (x1, y1_vis), (x1 + cl, y1_vis), color, t, cv2.LINE_AA)
    cv2.line(out, (x1, y1_vis), (x1, y1_vis + cl), color, t, cv2.LINE_AA)
    cv2.line(out, (x2, y1_vis), (x2 - cl, y1_vis), color, t, cv2.LINE_AA)
    cv2.line(out, (x2, y1_vis), (x2, y1_vis + cl), color, t, cv2.LINE_AA)
    cv2.line(out, (x1, y2), (x1 + cl, y2), color, t, cv2.LINE_AA)
    cv2.line(out, (x1, y2), (x1, y2 - cl), color, t, cv2.LINE_AA)
    cv2.line(out, (x2, y2), (x2 - cl, y2), color, t, cv2.LINE_AA)
    cv2.line(out, (x2, y2), (x2, y2 - cl), color, t, cv2.LINE_AA)

    # Piccolo badge discreto in basso a sinistra nella ROI (mai sopra il banner)
    tag = "ROI V-JEPA2 (2x) | ALARM" if (zoom_active and is_alarm) else ("ROI V-JEPA2 (2x)" if zoom_active else "V-JEPA2 FULL")
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = max(0.38, min(0.48, w / 2800.0))
    (tw, th), bl = cv2.getTextSize(tag, font, fs, 1)
    bx1 = max(6, x1 + 8)
    by2 = min(h - 6, y2 - 8)
    by1 = max(banner_h + 6, by2 - th - bl - 8)
    bx2 = min(w - 6, bx1 + tw + 14)
    if by2 > by1 and bx2 > bx1:
        sub = out[by1:by2, bx1:bx2]
        bg = np.full_like(sub, (18, 22, 28), dtype=np.uint8)
        cv2.addWeighted(bg, 0.70, sub, 0.30, 0, sub)
        cv2.rectangle(out, (bx1, by1), (bx1 + 3, by2), color, -1)
        cv2.putText(out, tag, (bx1 + 8, by2 - bl - 3), font, fs, (240, 244, 248), 1, cv2.LINE_AA)
    return out


class _CompatVideoWriter:
    """Scrive MP4 compatibile ovunque (H.264 via imageio-ffmpeg, fallback mp4v)."""

    def __init__(self, out_path: Path, fps: float, width: int, height: int) -> None:
        self._even_w = width - (width % 2)
        self._even_h = height - (height % 2)
        self._gen = None
        self._cv_writer = None

        try:
            import imageio_ffmpeg

            self._gen = imageio_ffmpeg.write_frames(
                str(out_path),
                (self._even_w, self._even_h),
                pix_fmt_in="bgr24",
                pix_fmt_out="yuv420p",
                fps=fps,
                codec="libx264",
                macro_block_size=1,
                output_params=["-movflags", "+faststart"],
            )
            self._gen.send(None)
        except Exception:
            self._gen = None
            self._cv_writer = cv2.VideoWriter(
                str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )

    def write(self, frame_bgr) -> None:
        if self._gen is not None:
            if frame_bgr.shape[1] != self._even_w or frame_bgr.shape[0] != self._even_h:
                frame_bgr = frame_bgr[: self._even_h, : self._even_w]
            self._gen.send(frame_bgr.tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def release(self) -> None:
        if self._gen is not None:
            self._gen.close()
            self._gen = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _load_optional_gt(video_path: Path) -> str | None:
    """Se presente nella struttura dataset/, mostra la ground truth reale a fine analisi."""
    label_path = video_path.parent.parent / "labels" / f"{video_path.stem}.json"
    if not label_path.is_file():
        return None
    with label_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    meta = data.get("metadata", {})
    return (
        f"label={data.get('label')} timestamp={data.get('timestamp')} "
        f"({meta.get('event_type', '?')}, {meta.get('time_of_day', '?')})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug visuale singolo video (YOLO+Tracking+Action)")
    parser.add_argument("--video", type=Path, required=True, help="Percorso al file .mp4 da analizzare")
    parser.add_argument(
        "--weights",
        type=str,
        nargs="+",
        default=None,
        help="Uno o piu' checkpoint action (.pt); omesso auto-rileva il campione E30/E19",
    )
    parser.add_argument(
        "--ensemble-weights",
        type=float,
        nargs="+",
        default=None,
        help="Pesi di voto per l'ensemble (es. 0.6 0.4)",
    )
    parser.add_argument("--yolo-weights", type=str, default=None, help="Pesi YOLO/YOLO-World")
    parser.add_argument("--yolo-world", action="store_true", help="Usa YOLO-World con classi rifiuti + attori")
    parser.add_argument("--no-yolo", action="store_true", help="Disabilita YOLO + ByteTrack (HUD pulito piu' veloce)")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--yolo-conf", type=float, default=None, help="Soglia confidenza YOLO (default 0.12 world / 0.25 coco)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Soglia di decisione (default 0.65 con E30 auto-rilevato, altrimenti 0.50)",
    )
    parser.add_argument("--persistence", type=int, default=config.PERSISTENCE_K)
    parser.add_argument("--gate", action="store_true", help="Applica gating YOLO sullo score dell'action model")
    parser.add_argument("--no-waste-blob", action="store_true", help="Disabilita box nuovi oggetti sullo sfondo (CCL)")
    parser.add_argument("--gradcam", action="store_true", help="Mostra heatmap Grad-CAM 3D (dove guarda la rete)")
    parser.add_argument(
        "--no-vision-overlay",
        action="store_true",
        help="Disabilita la visualizzazione dell'area Motion-Zoom 2x e mappa movimento di E30",
    )
    parser.add_argument("--tta-zoom-weight", type=float, default=None, help="Peso Motion-Zoom 2x + Flip-TTA")
    parser.add_argument("--tta-zoom-only-first", action="store_true", help="Applica TTA+Zoom solo al 1° modello")
    parser.add_argument("--oad-head", type=str, default=None, help="Checkpoint offline CausalLSTRHead (.pt)")
    parser.add_argument("--oad-blend", type=float, default=1.0, help="Peso blend OAD [0..1] (1.0=OAD puro, 0.5=50/50)")
    parser.add_argument("--no-oad", action="store_true", help="Disabilita auto-attivazione testa OAD E30")
    parser.add_argument("--fp16", action="store_true", help="Usa FP16 su CUDA")
    parser.add_argument("--no-fp16", action="store_true", help="Forza FP32")
    parser.add_argument("--out-dir", type=Path, default=Path("results_debug"))
    parser.add_argument("--show", action="store_true", help="Mostra finestra video live durante l'analisi")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.video.is_file():
        raise FileNotFoundError(f"Video non trovato: {args.video}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, meta = None, None
    ensemble_arg = None
    oad_head: CausalLSTRHead | None = None
    tta_zoom_weight = 0.0
    tta_zoom_only_first = False
    oad_blend = float(args.oad_blend)
    eff_threshold = float(config.THRESHOLD) if args.threshold is None else float(args.threshold)

    try:
        weights_paths = resolve_action_weights_list(args.weights)
    except FileNotFoundError:
        weights_paths = []

    if weights_paths:
        tta_zoom_weight, tta_zoom_only_first, use_fp16 = resolve_default_inference_config(args, weights_paths)
        use_fp16 = use_fp16 and (device.type == "cuda")
        oad_head_path, oad_blend, eff_threshold = resolve_default_oad_and_threshold(args, weights_paths)

        if args.ensemble_weights is not None:
            if len(args.ensemble_weights) != len(weights_paths):
                raise ValueError("--ensemble-weights deve avere la stessa lunghezza di --weights.")
            ens_w = [float(w) for w in args.ensemble_weights]
        else:
            ens_w = [1.0] * len(weights_paths)

        loaded = []
        for wp, ew in zip(weights_paths, ens_w):
            m, m_meta = load_checkpoint(wp, device=device, half=use_fp16)
            loaded.append((m, m_meta, ew))
            print(f"Caricato action model: {wp} ({m_meta.get('model_name')}, peso={ew}, fp16={use_fp16}) su {device}")
        model, meta = loaded[0][0], loaded[0][1]
        if len(loaded) > 1:
            ensemble_arg = loaded
        if oad_head_path is not None:
            if len(loaded) != 2:
                raise ValueError(f"--oad-head richiede 2 modelli, trovati {len(loaded)}.")
            oad_head, oad_meta = load_oad_checkpoint(oad_head_path, device=device)
            print(
                f"Caricata testa OAD causale: {oad_head_path} "
                f"(variant={oad_meta.get('variant', '?')}, blend={oad_blend}, thr={eff_threshold})"
            )
    else:
        print(
            "[AVVISO] Nessun checkpoint action trovato in weights/. "
            "Avvio in modalita' anteprima SOLO YOLO + Tracking."
        )

    detector = None
    if not args.no_yolo:
        yolo_conf = args.yolo_conf if args.yolo_conf is not None else (0.12 if args.yolo_world else 0.25)
        detector = ActorDetectorTracker(
            weights=args.yolo_weights,
            tracker=args.tracker,
            conf=yolo_conf,
            device="0" if device.type == "cuda" else "cpu",
            yolo_world=args.yolo_world,
        )
        print(f"Detector caricato: {detector.weights_path} (conf={yolo_conf})")
    postprocessor = OnlineDumpingPostprocessor(
        threshold=eff_threshold,
        persistence_k=args.persistence,
        smooth_prev=config.SMOOTH_PREV,
        onset_rule=config.ONSET_RULE,
    )

    cap_info = cv2.VideoCapture(str(args.video))
    fps = float(cap_info.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1e-3:
        fps = 30.0
    w = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_info.release()

    out_video = args.out_dir / f"{args.video.stem}_annotated.mp4"
    writer = _CompatVideoWriter(out_video, fps=fps, width=w, height=h)
    waste_detector = None if args.no_waste_blob else AbandonedObjectDetector()
    gradcam = VideoGradCAM(model, str((meta or {}).get("model_name", ""))) if (args.gradcam and model is not None) else None
    label_counts: Counter[str] = Counter()

    show_vision = (not args.no_vision_overlay) and (tta_zoom_weight > 0.0)
    vision_buf: deque[np.ndarray] = deque(maxlen=config.CLIP_LEN)
    vision_next_t = 0.0
    vision_box: tuple[int, int, int, int] | None = None
    vision_peak = 0.0
    vision_map: np.ndarray | None = None

    def _on_frame(
        frame_bgr,
        t_sec: float,
        tracks: list[TrackedObject],
        last_decision: ChunkDecision | None,
        pp: OnlineDumpingPostprocessor,
    ) -> None:
        nonlocal vision_next_t, vision_box, vision_peak, vision_map
        all_tracks = list(tracks)
        if waste_detector is not None:
            all_tracks.extend(waste_detector.update(frame_bgr, tracks, timestamp_sec=t_sec))
        for obj in all_tracks:
            label_counts[obj.label] += 1
        last_prob = (
            (last_decision.gated_prob if args.gate else last_decision.raw_prob)
            if last_decision is not None
            else None
        )
        base_frame = frame_bgr
        if show_vision:
            if t_sec + 1e-6 >= vision_next_t:
                vision_buf.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                vision_next_t += 1.0 / config.TARGET_FPS
                if len(vision_buf) >= 2:
                    vision_box, vision_peak, vision_map = compute_motion_crop_and_map(
                        list(vision_buf), zoom_frac=0.55, min_motion=5.0
                    )
            base_frame = overlay_model_vision(
                base_frame,
                zoom_box=vision_box,
                motion_peak=vision_peak,
                energy_map=vision_map,
                zoom_gate=8.0,
                prob=last_prob,
                threshold=eff_threshold,
            )
        if gradcam is not None:
            base_frame = overlay_gradcam(base_frame, gradcam.last_cam, last_prob, eff_threshold)
        clean_tracks = _filter_visual_tracks(
            all_tracks,
            frame_shape=(frame_bgr.shape[0], frame_bgr.shape[1]),
            zoom_box=vision_box if (show_vision and vision_peak >= 8.0) else None,
        )
        chunk_range = (last_decision.t_start, last_decision.t_end) if last_decision is not None else None
        annotated = draw_hud(
            frame_bgr=base_frame,
            timestamp_sec=t_sec,
            tracks=clean_tracks,
            last_prob=last_prob,
            threshold=eff_threshold,
            chunk_range=chunk_range,
            onset=pp.onset,
        )
        writer.write(annotated)
        if args.show:
            cv2.imshow("IWDD Debug (premi Q per uscire)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

    print(f"\nAnalisi di: {args.video} (thr={eff_threshold}, tta_zoom={tta_zoom_weight}, oad={oad_head is not None})")
    try:
        onset, decisions = analyze_video_streaming(
            video_path=args.video,
            model=model,
            meta=meta,
            device=device,
            postprocessor=postprocessor,
            detector=detector,
            yolo_every_frame=(detector is not None),
            verbose=True,
            frame_callback=_on_frame,
            chunk_predictor=gradcam,
            ensemble=ensemble_arg,
            tta_zoom_weight=tta_zoom_weight,
            tta_zoom_only_first=tta_zoom_only_first,
            oad_head=oad_head,
            oad_blend=oad_blend,
        )
    except KeyboardInterrupt:
        onset = postprocessor.onset
        decisions = []
    finally:
        if gradcam is not None:
            gradcam.close()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    out_txt = args.out_dir / f"{args.video.stem}.txt"
    with out_txt.open("w", encoding="utf-8") as f:
        if model is not None and onset is not None:
            f.write(str(onset))

    print(f"\nVideo annotato salvato in : {out_video}")
    print(f"Output ufficiale .txt    : {out_txt} -> {onset!r}")
    if label_counts:
        summary = ", ".join(f"{k}: {v}" for k, v in label_counts.most_common())
        print(f"Detection (somma frame)  : {summary}")
    else:
        print("Detection (somma frame)  : nessuna")
    gt_info = _load_optional_gt(args.video)
    if gt_info:
        print(f"Ground truth reale       : {gt_info}")
    if model is not None and not decisions:
        print("Nota: nessun chunk completato prima dell'interruzione.")


if __name__ == "__main__":
    main()
