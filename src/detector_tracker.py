"""Detection + Tracking attori (YOLO + ByteTrack/BoT-SORT) e visualizzazione HUD.

Usa modelli Ultralytics pre-addestrati su COCO filtrando le classi attive
(person, bicycle, car, motorcycle, truck) senza alcun training aggiuntivo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

import config

# Classi COCO rilevanti per rilevamento attori / veicoli (Fase 4)
ACTIVE_COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    7: "truck",
}

_PALETTE: tuple[tuple[int, int, int], ...] = (
    (60, 220, 100),
    (255, 170, 40),
    (230, 90, 230),
    (80, 200, 255),
    (70, 130, 255),
    (180, 240, 70),
)


@dataclass(frozen=True)
class TrackedObject:
    """Singola detection tracciata su un frame."""

    track_id: int | None
    cls_id: int
    label: str
    conf: float
    xyxy: tuple[int, int, int, int]


def resolve_yolo_weights(weights: str | Path | None = None) -> str:
    """Risolve il percorso pesi YOLO privilegiando i file locali in weights/."""
    if weights is not None:
        return str(weights)
    for candidate in ("yolov8n.pt", "yolo11n.pt", "yolov8s.pt", "yolo11s.pt"):
        local = config.WEIGHTS_DIR / candidate
        if local.is_file():
            return str(local)
    return str(config.WEIGHTS_DIR / "yolov8n.pt")


class ActorDetectorTracker:
    """Wrapper per Ultralytics YOLO + tracker persistente per video."""

    def __init__(
        self,
        weights: str | Path | None = None,
        tracker: str = "bytetrack.yaml",
        conf: float = 0.25,
        imgsz: int = 640,
        device: str | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Pacchetto `ultralytics` mancante. Installalo con: pip install ultralytics lap"
            ) from exc

        self.weights_path = resolve_yolo_weights(weights)
        self.model = YOLO(self.weights_path)
        self.tracker = tracker
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.active_ids = sorted(ACTIVE_COCO_CLASSES)

    def reset(self) -> None:
        """Azzera lo stato delle tracce tra un video e il successivo."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            predictor.trackers = []

    def update(self, frame_bgr: np.ndarray) -> list[TrackedObject]:
        """Esegue detection + tracking sul frame BGR corrente."""
        kwargs = {
            "source": frame_bgr,
            "persist": True,
            "classes": self.active_ids,
            "tracker": self.tracker,
            "conf": self.conf,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model.track(**kwargs)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        xyxys = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(clss)

        tracked: list[TrackedObject] = []
        for box, conf, cls_id, tid in zip(xyxys, confs, clss, ids):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            label = ACTIVE_COCO_CLASSES.get(int(cls_id), str(cls_id))
            tracked.append(
                TrackedObject(
                    track_id=int(tid) if tid is not None else None,
                    cls_id=int(cls_id),
                    label=label,
                    conf=float(conf),
                    xyxy=(x1, y1, x2, y2),
                )
            )
        return tracked


def draw_tracks(frame_bgr: np.ndarray, tracks: Sequence[TrackedObject]) -> np.ndarray:
    """Disegna bounding box, classe e track_id sul frame."""
    canvas = frame_bgr.copy()
    for obj in tracks:
        x1, y1, x2, y2 = obj.xyxy
        color_idx = (obj.track_id if obj.track_id is not None else obj.cls_id) % len(_PALETTE)
        color = _PALETTE[color_idx]

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{obj.label} #{obj.track_id} {obj.conf:.2f}" if obj.track_id is not None else f"{obj.label} {obj.conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(canvas, (x1, y_top), (x1 + tw + 8, y_top + th + baseline + 6), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 4, y_top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )
    return canvas


def draw_hud(
    frame_bgr: np.ndarray,
    timestamp_sec: float,
    tracks: Sequence[TrackedObject],
    last_prob: float | None,
    threshold: float,
    chunk_range: tuple[float, float] | None,
    onset: int | None,
) -> np.ndarray:
    """Disegna l'overlay diagnostico (tempo, barra probabilita', stato allarme)."""
    canvas = draw_tracks(frame_bgr, tracks)
    h, w = canvas.shape[:2]

    banner_h = 74
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 20, 26), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    actors_summary = ", ".join(
        f"{o.label}#{o.track_id if o.track_id is not None else '?'}" for o in tracks[:5]
    ) or "nessuno"
    line1 = f"t={timestamp_sec:5.2f}s | Attori({len(tracks)}): {actors_summary}"
    cv2.putText(canvas, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 240, 245), 2, cv2.LINE_AA)

    if last_prob is None:
        line2 = f"Action model: in attesa primo chunk ({config.CLIP_SEC:.1f}s)..."
        prob_val = 0.0
    else:
        c0, c1 = chunk_range or (0.0, 0.0)
        line2 = f"Chunk [{c0:.1f}s->{c1:.1f}s] prob={last_prob:.3f} (soglia={threshold:.2f})"
        prob_val = max(0.0, min(1.0, last_prob))

    cv2.putText(canvas, line2, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200, 220, 255), 1, cv2.LINE_AA)

    # Barra probabilita' a destra
    bar_w = min(220, max(120, w // 5))
    bx1 = w - bar_w - 20
    by1, by2 = 16, 34
    cv2.rectangle(canvas, (bx1, by1), (bx1 + bar_w, by2), (70, 75, 85), -1)
    fill_color = (40, 60, 240) if prob_val >= threshold else (70, 200, 110)
    cv2.rectangle(canvas, (bx1, by1), (bx1 + int(bar_w * prob_val), by2), fill_color, -1)
    tx = bx1 + int(bar_w * max(0.0, min(1.0, threshold)))
    cv2.line(canvas, (tx, by1 - 2), (tx, by2 + 2), (255, 255, 255), 2)

    if onset is not None:
        status_txt = f"DUMPING RILEVATO! ONSET = {onset}s"
        status_col = (40, 40, 235)
    else:
        status_txt = "STATO: NORMALE"
        status_col = (70, 190, 90)
    cv2.putText(canvas, status_txt, (bx1, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_col, 2, cv2.LINE_AA)
    return canvas
