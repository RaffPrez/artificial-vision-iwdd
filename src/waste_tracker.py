"""Rilevamento rifiuti YOLO-Waste + Background Modeling causale per nuovi rifiuti stazionari."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class WasteDetection:
    """Singola detection grezza di un rifiuto da detector esterno."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixel
    conf: float
    label: str = "waste"


@dataclass
class WasteTrack:
    """Traccia temporale di un candidato o rifiuto confermato."""

    track_id: int
    bbox: tuple[float, float, float, float]
    first_center: tuple[float, float]
    last_center: tuple[float, float]
    first_t: float
    last_t: float
    hits: int
    max_conf: float
    last_conf: float
    fg_diff: float
    confirmed: bool = False
    confirmed_t: float | None = None


def _bbox_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _bbox_center(b: tuple[float, float, float, float]) -> tuple[float, float]:
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))


def _point_in_box(pt: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _bbox_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 0.0 else 0.0


class NewWasteTracker:
    """Traccia i rifiuti e conferma solo quelli NUOVI e STAZIONARI rispetto allo sfondo iniziale.

    Logica 100% causale:
      1. Warmup iniziale (``t <= bg_warmup_sec``): media incrementale dello sfondo ``ref_gray`` e
         memorizzazione di eventuali box di rifiuti gia' presenti (discariche pre-esistenti ignorate).
      2. Oltre il warmup: scarta detection su zone di sfondo iniziale, associa le nuove detection,
         verifica stazionarieta' (drift basso) + reale variazione di aspetto (``fg_diff >= fg_diff_thr``)
         per ``min_persist_frames`` frame consecutivi/vicini prima di confermare e bloccare la box.
    """

    def __init__(
        self,
        bg_warmup_sec: float = 1.0,
        bg_iou_thr: float = 0.30,
        match_iou_thr: float = 0.20,
        match_dist_frac: float = 0.05,
        max_drift_frac: float = 0.06,
        min_persist_frames: int = 4,
        fg_diff_thr: float = 15.0,
        max_missed_sec: float = 3.0,
        min_conf: float = 0.25,
        max_box_area_frac: float = 0.25,
    ) -> None:
        self.bg_warmup_sec = float(bg_warmup_sec)
        self.bg_iou_thr = float(bg_iou_thr)
        self.match_iou_thr = float(match_iou_thr)
        self.match_dist_frac = float(match_dist_frac)
        self.max_drift_frac = float(max_drift_frac)
        self.min_persist_frames = int(min_persist_frames)
        self.fg_diff_thr = float(fg_diff_thr)
        self.max_missed_sec = float(max_missed_sec)
        self.min_conf = float(min_conf)
        self.max_box_area_frac = float(max_box_area_frac)
        self.reset()

    def reset(self) -> None:
        """Azzera lo stato per iniziare un nuovo video."""
        self.ref_gray: np.ndarray | None = None
        self.ref_count: int = 0
        self.bg_boxes: list[tuple[float, float, float, float]] = []
        self.tracks: list[WasteTrack] = []
        self._next_id: int = 1

    @staticmethod
    def _to_gray(frame_bgr: np.ndarray) -> np.ndarray:
        if frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return frame_bgr.astype(np.float32)

    def _is_valid_det(self, det: WasteDetection, frame_area: float) -> bool:
        if float(det.conf) < self.min_conf:
            return False
        area = _bbox_area(det.bbox)
        if area <= 0.0 or frame_area <= 0.0:
            return False
        return (area / frame_area) <= self.max_box_area_frac

    def _is_preexisting_background(self, bbox: tuple[float, float, float, float]) -> bool:
        center = _bbox_center(bbox)
        for bg in self.bg_boxes:
            if _bbox_iou(bbox, bg) >= self.bg_iou_thr or _point_in_box(center, bg):
                return True
        return False

    def _compute_fg_diff(
        self, gray: np.ndarray, bbox: tuple[float, float, float, float]
    ) -> float:
        if self.ref_gray is None:
            return 0.0
        h, w = gray.shape[:2]
        x1 = max(0, min(w - 1, int(math.floor(bbox[0]))))
        y1 = max(0, min(h - 1, int(math.floor(bbox[1]))))
        x2 = max(0, min(w, int(math.ceil(bbox[2]))))
        y2 = max(0, min(h, int(math.ceil(bbox[3]))))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        patch_diff = np.abs(gray[y1:y2, x1:x2] - self.ref_gray[y1:y2, x1:x2])
        return float(np.mean(patch_diff))

    def update(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[WasteDetection],
        timestamp_sec: float,
    ) -> list[WasteTrack]:
        """Aggiorna background model/tracce e restituisce le tracce confermate finora."""
        h, w = frame_bgr.shape[:2]
        frame_area = float(w * h)
        diag = max(1.0, math.hypot(w, h))
        gray = self._to_gray(frame_bgr)
        ts = float(timestamp_sec)

        if self.ref_gray is None or ts <= self.bg_warmup_sec:
            if self.ref_gray is None:
                self.ref_gray = gray.copy()
                self.ref_count = 1
            else:
                self.ref_count += 1
                self.ref_gray += (gray - self.ref_gray) / float(self.ref_count)
            for det in detections:
                if self._is_valid_det(det, frame_area):
                    self.bg_boxes.append(tuple(float(v) for v in det.bbox))  # type: ignore[arg-type]
            return []

        filtered = [
            det
            for det in detections
            if self._is_valid_det(det, frame_area) and not self._is_preexisting_background(det.bbox)
        ]
        filtered.sort(key=lambda d: d.conf, reverse=True)

        matched_tracks: set[int] = set()
        for det in filtered:
            c_det = _bbox_center(det.bbox)
            best_idx = -1
            best_score = (-1.0, -float("inf"))
            for i, tr in enumerate(self.tracks):
                if i in matched_tracks:
                    continue
                iou = _bbox_iou(det.bbox, tr.bbox)
                dist_norm = math.hypot(c_det[0] - tr.last_center[0], c_det[1] - tr.last_center[1]) / diag
                if iou >= self.match_iou_thr or dist_norm <= self.match_dist_frac:
                    score = (iou, -dist_norm)
                    if score > best_score:
                        best_score = score
                        best_idx = i

            fg_diff = self._compute_fg_diff(gray, det.bbox)
            if best_idx >= 0:
                matched_tracks.add(best_idx)
                tr = self.tracks[best_idx]
                tr.bbox = tuple(float(v) for v in det.bbox)  # type: ignore[assignment]
                tr.last_center = c_det
                tr.last_t = ts
                tr.hits += 1
                tr.last_conf = float(det.conf)
                tr.max_conf = max(tr.max_conf, float(det.conf))
                tr.fg_diff = fg_diff
                if not tr.confirmed:
                    drift = (
                        math.hypot(tr.last_center[0] - tr.first_center[0], tr.last_center[1] - tr.first_center[1])
                        / diag
                    )
                    if drift > self.max_drift_frac:
                        tr.first_center = tr.last_center
                        tr.first_t = ts
                        tr.hits = 1
                    elif tr.hits >= self.min_persist_frames and tr.fg_diff >= self.fg_diff_thr:
                        tr.confirmed = True
                        tr.confirmed_t = ts
            else:
                new_tr = WasteTrack(
                    track_id=self._next_id,
                    bbox=tuple(float(v) for v in det.bbox),  # type: ignore[arg-type]
                    first_center=c_det,
                    last_center=c_det,
                    first_t=ts,
                    last_t=ts,
                    hits=1,
                    max_conf=float(det.conf),
                    last_conf=float(det.conf),
                    fg_diff=fg_diff,
                    confirmed=(self.min_persist_frames <= 1 and fg_diff >= self.fg_diff_thr),
                    confirmed_t=(ts if (self.min_persist_frames <= 1 and fg_diff >= self.fg_diff_thr) else None),
                )
                self._next_id += 1
                matched_tracks.add(len(self.tracks))
                self.tracks.append(new_tr)

        self.tracks = [
            tr for tr in self.tracks if tr.confirmed or (ts - tr.last_t <= self.max_missed_sec)
        ]
        return [tr for tr in self.tracks if tr.confirmed]

    def chunk_new_waste_score(
        self, t_start: float, t_end: float, lookback_sec: float = 1.5
    ) -> float:
        """Restituisce la confidenza max delle tracce confermate nella finestra causale."""
        scores = [
            tr.max_conf
            for tr in self.tracks
            if tr.confirmed
            and tr.confirmed_t is not None
            and (t_start - lookback_sec) <= tr.confirmed_t <= t_end
        ]
        return float(max(scores)) if scores else 0.0


class WasteDetector:
    """Wrapper leggero per YOLO-Waste (.pt locale addestrato su rifiuti)."""

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.25,
        imgsz: int = 640,
        device: str = "cpu",
    ) -> None:
        weights_path = Path(weights)
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Pesi YOLO-Waste non trovati: {weights_path}. Addestra o scarica prima con train_yolo_waste.py."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Pacchetto `ultralytics` mancante. Installalo con: pip install ultralytics"
            ) from exc

        self.weights_path = weights_path
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.model = YOLO(str(weights_path))

    def predict(self, frame_bgr: np.ndarray) -> list[WasteDetection]:
        """Esegue inferenza su un singolo frame BGR e restituisce le WasteDetection."""
        results = self.model.predict(
            frame_bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        out: list[WasteDetection] = []
        for (x1, y1, x2, y2), c in zip(xyxy_arr, conf_arr):
            out.append(
                WasteDetection(
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    conf=float(c),
                    label="waste",
                )
            )
        return out


def draw_waste_tracks(frame_bgr: np.ndarray, tracks: Sequence[WasteTrack]) -> np.ndarray:
    """Disegna rettangolo e badge dei nuovi rifiuti confermati sopra il frame."""
    canvas = frame_bgr.copy()
    color = (0, 90, 255)  # BGR arancione-rosso ad alta visibilita'
    for tr in tracks:
        if not tr.confirmed:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in tr.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        t_lbl = f" @{tr.confirmed_t:.0f}s" if tr.confirmed_t is not None else ""
        tag = f"RIFIUTO #{tr.track_id} {tr.last_conf:.2f}{t_lbl}"
        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(canvas, (x1, y_top), (x1 + tw + 8, y_top + th + baseline + 6), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 4, y_top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas
