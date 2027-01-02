"""Analisi visuale locale su singolo video: YOLO + ByteTrack + Action Model chunk-per-chunk.

Produce nella cartella di output:
1. `<video>_annotated.mp4` con bounding box, track_id, probabilita' del chunk e stato allarme.
2. `<video>.txt` con il solo intero dell'onset (ultimo secondo del chunk rilevato) o vuoto.
"""

from __future__ import annotations

import argparse
from collections import Counter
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

    def _on_frame(
        frame_bgr,
        t_sec: float,
        tracks: list[TrackedObject],
        last_decision: ChunkDecision | None,
        pp: OnlineDumpingPostprocessor,
    ) -> None:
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
        base_frame = (
            overlay_gradcam(frame_bgr, gradcam.last_cam, last_prob, eff_threshold)
            if gradcam is not None
            else frame_bgr
        )
        chunk_range = (last_decision.t_start, last_decision.t_end) if last_decision is not None else None
        annotated = draw_hud(
            frame_bgr=base_frame,
            timestamp_sec=t_sec,
            tracks=all_tracks,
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
