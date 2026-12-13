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
import torch

import config
from src.detector_tracker import AbandonedObjectDetector, ActorDetectorTracker, TrackedObject, draw_hud
from src.model import load_checkpoint
from src.postprocess import ChunkDecision, OnlineDumpingPostprocessor
from test import analyze_video_streaming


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
        type=Path,
        default=config.WEIGHTS_DIR / "r2plus1d_v1.pt",
        help="Pesi action (.pt). Se assenti gira in anteprima solo YOLO+Tracking",
    )
    parser.add_argument("--yolo-weights", type=str, default=None, help="Pesi YOLO/YOLO-World")
    parser.add_argument("--yolo-world", action="store_true", help="Usa YOLO-World con classi rifiuti + attori")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--yolo-conf", type=float, default=None, help="Soglia confidenza YOLO (default 0.12 world / 0.25 coco)")
    parser.add_argument("--threshold", type=float, default=config.THRESHOLD)
    parser.add_argument("--persistence", type=int, default=config.PERSISTENCE_K)
    parser.add_argument("--gate", action="store_true", help="Applica gating YOLO sullo score dell'action model")
    parser.add_argument("--no-waste-blob", action="store_true", help="Disabilita box nuovi oggetti sullo sfondo (CCL)")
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
    if args.weights.is_file():
        model, meta = load_checkpoint(args.weights, device=device)
        print(f"Caricato action model: {args.weights} ({meta.get('model_name')}) su {device}")
    else:
        print(
            f"[AVVISO] Checkpoint '{args.weights}' non ancora presente. "
            "Avvio in modalita' anteprima SOLO YOLO + Tracking (appena finisce Colab copia il .pt in weights/)."
        )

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
        threshold=args.threshold,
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
        chunk_range = (last_decision.t_start, last_decision.t_end) if last_decision is not None else None
        annotated = draw_hud(
            frame_bgr=frame_bgr,
            timestamp_sec=t_sec,
            tracks=all_tracks,
            last_prob=last_prob,
            threshold=args.threshold,
            chunk_range=chunk_range,
            onset=pp.onset,
        )
        writer.write(annotated)
        if args.show:
            cv2.imshow("IWDD Debug (premi Q per uscire)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

    print(f"\nAnalisi di: {args.video}")
    try:
        onset, decisions = analyze_video_streaming(
            video_path=args.video,
            model=model,
            meta=meta,
            device=device,
            postprocessor=postprocessor,
            detector=detector,
            yolo_every_frame=True,
            verbose=True,
            frame_callback=_on_frame,
        )
    except KeyboardInterrupt:
        onset = postprocessor.onset
        decisions = []
    finally:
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
