"""Detection + Tracking attori (YOLO + ByteTrack/BoT-SORT) e visualizzazione HUD.

Usa modelli Ultralytics pre-addestrati su COCO filtrando le classi attive
(person, bicycle, car, motorcycle, truck) senza alcun training aggiuntivo.
"""

from __future__ import annotations

import math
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

ACTOR_LABELS: set[str] = {"person", "bicycle", "car", "motorcycle", "truck"}
_WASTE_COLOR = (30, 40, 245)  # Rosso acceso per evidenziare rifiuti/buste/scatole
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
    is_waste: bool = False


def resolve_yolo_weights(weights: str | Path | None = None, yolo_world: bool = False) -> str:
    """Risolve il percorso pesi YOLO privilegiando i file locali in weights/."""
    if weights is not None:
        p = Path(weights)
        if not p.is_file() and p.parent == Path("."):
            return str(config.WEIGHTS_DIR / p.name)
        return str(weights)
    if yolo_world:
        for candidate in ("yoloworld_iwdd.pt", "yolov8s-worldv2.pt"):
            local = config.WEIGHTS_DIR / candidate
            if local.is_file():
                return str(local)
        return str(config.WEIGHTS_DIR / "yolov8s-worldv2.pt")
    for candidate in ("yolov8n.pt", "yolo11n.pt", "yolov8s.pt", "yolo11s.pt"):
        local = config.WEIGHTS_DIR / candidate
        if local.is_file():
            return str(local)
    return str(config.WEIGHTS_DIR / "yolov8n.pt")


class ActorDetectorTracker:
    """Wrapper per Ultralytics YOLO / YOLO-World + tracker persistente per video."""

    def __init__(
        self,
        weights: str | Path | None = None,
        tracker: str = "bytetrack.yaml",
        conf: float = 0.25,
        imgsz: int = 640,
        device: str | None = None,
        yolo_world: bool = False,
        classes: Sequence[str] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Pacchetto `ultralytics` mancante. Installalo con: pip install ultralytics lap"
            ) from exc

        self.weights_path = resolve_yolo_weights(weights, yolo_world=yolo_world)
        self.model = YOLO(self.weights_path)
        if classes is not None and hasattr(self.model, "set_classes"):
            self.model.set_classes(list(classes))

        self.tracker = tracker
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device

        names = self.model.names
        if isinstance(names, dict):
            self.id_to_name = {int(k): str(v) for k, v in names.items()}
        else:
            self.id_to_name = {i: str(v) for i, v in enumerate(names)}

        # Se e' un modello COCO standard (80 classi), filtra solo attori; altrimenti usa tutte le classi custom
        is_standard_coco = len(self.id_to_name) == 80 and "person" in self.id_to_name.values()
        self.active_ids: list[int] | None = sorted(ACTIVE_COCO_CLASSES) if is_standard_coco else None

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
            "tracker": self.tracker,
            "conf": self.conf,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.active_ids is not None:
            kwargs["classes"] = self.active_ids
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
            label = self.id_to_name.get(int(cls_id), ACTIVE_COCO_CLASSES.get(int(cls_id), str(cls_id)))
            is_waste = label not in ACTOR_LABELS
            tracked.append(
                TrackedObject(
                    track_id=int(tid) if tid is not None else None,
                    cls_id=int(cls_id),
                    label=label,
                    conf=float(conf),
                    xyxy=(x1, y1, x2, y2),
                    is_waste=is_waste,
                )
            )
        return tracked


@dataclass
class _BlobCandidate:
    """Candidato oggetto abbandonato/lanciato tracciato tramite CCL e tempo reale."""

    cid: int
    xyxy: tuple[int, int, int, int]
    cx: float
    cy: float
    last_seen_t: float
    static_sec: float = 0.0
    near_actor: bool = False
    confirmed: bool = False
    absent_unoccluded_sec: float = 0.0
    actor_overlap_sec: float = 0.0


class AbandonedObjectDetector:
    """Rilevatore generale (indipendente da FPS/risoluzione/luce) di rifiuti abbandonati."""

    def __init__(
        self,
        warmup_sec: float = 0.5,
        confirm_static_sec: float = 0.65,
        actor_trail_tau_sec: float = 2.5,
        unconfirmed_miss_sec: float = 0.35,
        confirmed_gone_sec: float = 1.5,
        work_width: int = 640,
    ) -> None:
        self.warmup_sec = float(warmup_sec)
        self.confirm_static_sec = float(confirm_static_sec)
        self.actor_trail_tau_sec = float(actor_trail_tau_sec)
        self.unconfirmed_miss_sec = float(unconfirmed_miss_sec)
        self.confirmed_gone_sec = float(confirmed_gone_sec)
        self.work_width = int(work_width)
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.reset()

    def reset(self) -> None:
        self._bg: np.ndarray | None = None
        self._fast_ema: np.ndarray | None = None
        self._recent_actor: np.ndarray | None = None
        self._init_actor_mask: np.ndarray | None = None
        self._init_clear_sec: np.ndarray | None = None
        self._last_ts: float | None = None
        self._elapsed: float = 0.0
        self._next_cid = 1
        self._candidates: list[_BlobCandidate] = []

    @staticmethod
    def _grad_mag(img_f32: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_f32, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)

    def update(
        self,
        frame_bgr: np.ndarray,
        actors: Sequence[TrackedObject],
        timestamp_sec: float | None = None,
    ) -> list[TrackedObject]:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self.work_width / max(1, w))
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_bgr
        blur = cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)

        if timestamp_sec is not None:
            dt = 0.0 if self._last_ts is None else max(1e-3, float(timestamp_sec) - self._last_ts)
            self._last_ts = float(timestamp_sec)
        else:
            dt = 0.0 if self._last_ts is None else (1.0 / 30.0)
            self._last_ts = self._elapsed + dt
        self._elapsed += dt

        # Maschera proporzionale degli attori (include gambe/braccia/ombre ai bordi)
        actor_mask = np.zeros((sh, sw), dtype=np.uint8)
        recent_stamp = np.zeros((sh, sw), dtype=np.uint8)
        raw_actor_boxes: list[tuple[int, int, int, int]] = []
        pad_prox = max(18, int(round(0.08 * sw)))
        for obj in actors:
            if obj.is_waste:
                continue
            x1, y1, x2, y2 = (int(round(v * scale)) for v in obj.xyxy)
            raw_actor_boxes.append((max(0, x1), max(0, y1), min(sw, x2), min(sh, y2)))
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            px = max(4, int(round(0.14 * bw)))
            pt = max(4, int(round(0.08 * bh)))
            pb = max(5, int(round(0.16 * bh)))
            x1c, y1c = max(0, x1 - px), max(0, y1 - pt)
            x2c, y2c = min(sw, x2 + px), min(sh, y2 + pb)
            if x2c > x1c and y2c > y1c:
                actor_mask[y1c:y2c, x1c:x2c] = 1
            rx1, ry1 = max(0, x1 - pad_prox), max(0, y1 - pad_prox)
            rx2, ry2 = min(sw, x2 + pad_prox), min(sh, y2 + pad_prox)
            if rx2 > rx1 and ry2 > ry1:
                recent_stamp[ry1:ry2, rx1:rx2] = 1

        if self._bg is None:
            self._bg = blur.copy()
            self._fast_ema = blur.copy()
            self._recent_actor = recent_stamp.astype(np.float32)
            self._init_actor_mask = actor_mask.copy()
            self._init_clear_sec = np.zeros((sh, sw), dtype=np.float32)
            return []

        assert (
            self._fast_ema is not None
            and self._recent_actor is not None
            and self._init_actor_mask is not None
            and self._init_clear_sec is not None
        )

        # Aggiornamenti temporali indipendenti dagli FPS
        decay_trail = math.exp(-dt / max(1e-3, self.actor_trail_tau_sec))
        self._recent_actor = np.maximum(self._recent_actor * decay_trail, recent_stamp.astype(np.float32))

        alpha_fast = 1.0 - math.exp(-dt / 0.25)
        instability = np.max(np.abs(blur - self._fast_ema), axis=2)
        self._fast_ema = (1.0 - alpha_fast) * self._fast_ema + alpha_fast * blur

        # Maschera degli oggetti gia' confermati (mai assorbiti nello sfondo)
        locked_mask = np.zeros((sh, sw), dtype=np.uint8)
        for cand in self._candidates:
            if cand.confirmed:
                lx1, ly1, lx2, ly2 = cand.xyxy
                locked_mask[max(0, ly1 - 2) : min(sh, ly2 + 2), max(0, lx1 - 2) : min(sw, lx2 + 2)] = 1

        # Adattamento soglia alla luminosita' della scena (robusto anche a rumore notturno)
        mean_luma = float(np.mean(blur))
        base_thresh = max(24.0, min(35.0, 21.0 + 0.09 * mean_luma))

        diff_bgr = np.max(np.abs(blur - self._bg), axis=2)
        grad_diff = np.abs(self._grad_mag(blur) - self._grad_mag(self._bg))
        # Filtro anti-ombra: accetta pixel con cambio forte o cambio di contorni/struttura
        is_changed = (diff_bgr >= base_thresh * 1.45) | (
            (diff_bgr >= base_thresh) & (grad_diff >= 12.0)
        )
        fg = is_changed.astype(np.uint8) * 255
        fg[actor_mask > 0] = 0

        # Se un veicolo presente a t=0 se ne va, aggiorna gradualmente quella zona una volta stabile
        init_quiet = (self._init_actor_mask > 0) & (actor_mask == 0) & (instability < 8.0)
        self._init_clear_sec[init_quiet] += dt
        self._init_clear_sec[~init_quiet] = 0.0
        ready_bg_fix = init_quiet & (self._init_clear_sec >= 0.6)
        if np.any(ready_bg_fix):
            self._bg[ready_bg_fix] = blur[ready_bg_fix]
            self._init_actor_mask[ready_bg_fix] = 0
        fg[self._init_actor_mask > 0] = 0

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._k_close)

        # Aggiornamento lento dello sfondo solo su pixel fermi, fuori da attori e fuori da rifiuti confermati
        alpha_bg = 1.0 - math.exp(-dt / 45.0)
        quiet_bg = (actor_mask == 0) & (locked_mask == 0) & (fg == 0) & (instability < 8.0)
        if np.any(quiet_bg):
            self._bg[quiet_bg] = (1.0 - alpha_bg) * self._bg[quiet_bg] + alpha_bg * blur[quiet_bg]

        if self._elapsed < self.warmup_sec:
            return []

        area_frame = sw * sh
        min_area = max(36, int(0.00014 * area_frame))
        max_area = int(0.025 * area_frame)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
        detections: list[tuple[tuple[int, int, int, int], float, float, bool, float]] = []
        for idx in range(1, num_labels):
            bx, by, bw, bh, area = (int(v) for v in stats[idx])
            if area < min_area or area > max_area:
                continue
            aspect = max(bw, bh) / max(1, min(bw, bh))
            if aspect > 4.5:
                continue
            roi_instab = float(np.mean(instability[by : by + bh, bx : bx + bw]))
            near = float(np.max(self._recent_actor[by : by + bh, bx : bx + bw])) > 0.15
            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
            detections.append(((bx, by, bx + bw, by + bh), cx, cy, near, roi_instab))

        matched: set[int] = set()
        max_dist = max(24.0, 0.05 * sw)
        for box, cx, cy, near, roi_instab in detections:
            best_i = -1
            best_d = max_dist
            for i, cand in enumerate(self._candidates):
                if i in matched:
                    continue
                dist = float(np.hypot(cx - cand.cx, cy - cand.cy))
                if dist < best_d:
                    best_d = dist
                    best_i = i
            if best_i >= 0:
                c = self._candidates[best_i]
                c.xyxy = box
                c.cx, c.cy = cx, cy
                c.last_seen_t = self._elapsed
                c.near_actor = c.near_actor or near
                c.absent_unoccluded_sec = 0.0
                if roi_instab < 14.0:
                    c.static_sec += dt
                if c.near_actor and c.static_sec >= self.confirm_static_sec:
                    c.confirmed = True
                matched.add(best_i)
            elif near:
                self._candidates.append(
                    _BlobCandidate(
                        cid=self._next_cid,
                        xyxy=box,
                        cx=cx,
                        cy=cy,
                        last_seen_t=self._elapsed,
                        static_sec=dt if roi_instab < 14.0 else 0.0,
                        near_actor=True,
                    )
                )
                self._next_cid += 1

        next_cands: list[_BlobCandidate] = []
        waste_objs: list[TrackedObject] = []
        inv_scale = 1.0 / scale
        for i, cand in enumerate(self._candidates):
            x1, y1, x2, y2 = cand.xyxy
            cand_area = max(1, (x2 - x1) * (y2 - y1))
            max_actor_ov = 0.0
            for ax1, ay1, ax2, ay2 in raw_actor_boxes:
                iw = max(0, min(x2, ax2) - max(x1, ax1))
                ih = max(0, min(y2, ay2) - max(y1, ay1))
                if iw > 0 and ih > 0:
                    max_actor_ov = max(max_actor_ov, (iw * ih) / cand_area)
            if max_actor_ov >= 0.45:
                cand.actor_overlap_sec += dt
            else:
                cand.actor_overlap_sec = 0.0
            # Se un attore YOLO copre stabilmente questa regione, e' quell'attore (non un rifiuto)
            if cand.actor_overlap_sec >= 0.8:
                continue

            if i in matched:
                keep = True
            elif cand.confirmed:
                # Se confermato: controlla se e' coperto da un attore o ancora diverso dallo sfondo
                x1c, y1c = max(0, x1), max(0, y1)
                x2c, y2c = min(sw, x2), min(sh, y2)
                occluded = bool(np.any(actor_mask[y1c:y2c, x1c:x2c] > 0))
                if occluded:
                    cand.absent_unoccluded_sec = 0.0
                else:
                    roi_diff = float(np.percentile(diff_bgr[y1c:y2c, x1c:x2c], 75)) if (x2c > x1c and y2c > y1c) else 0.0
                    if roi_diff >= base_thresh * 0.75:
                        cand.absent_unoccluded_sec = 0.0
                    else:
                        cand.absent_unoccluded_sec += dt
                keep = cand.absent_unoccluded_sec < self.confirmed_gone_sec
            else:
                keep = (self._elapsed - cand.last_seen_t) <= self.unconfirmed_miss_sec

            if keep:
                next_cands.append(cand)
                if cand.confirmed:
                    x1, y1, x2, y2 = (int(round(v * inv_scale)) for v in cand.xyxy)
                    conf = min(0.99, 0.55 + 0.10 * cand.static_sec)
                    waste_objs.append(
                        TrackedObject(
                            track_id=cand.cid,
                            cls_id=99,
                            label="WASTE",
                            conf=conf,
                            xyxy=(x1, y1, x2, y2),
                            is_waste=True,
                        )
                    )
        self._candidates = next_cands
        return waste_objs


def _draw_corner_box(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    corner_ratio: float = 0.18,
    fill_alpha: float = 0.0,
) -> None:
    """Disegna un box pulito (bordo sottile + angoli marcati, stile professionale)."""
    if fill_alpha > 0.0 and x2 > x1 and y2 > y1:
        roi = canvas[y1:y2, x1:x2]
        tint = np.full_like(roi, color, dtype=np.uint8)
        cv2.addWeighted(tint, fill_alpha, roi, 1.0 - fill_alpha, 0, roi)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    cl = max(8, min(26, int(round(min(bw, bh) * corner_ratio))))
    t = max(2, int(thickness))
    # 4 angoli
    cv2.line(canvas, (x1, y1), (x1 + cl, y1), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x1, y1), (x1, y1 + cl), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2 - cl, y1), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2, y1 + cl), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1 + cl, y2), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1, y2 - cl), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2 - cl, y2), color, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2, y2 - cl), color, t, cv2.LINE_AA)


def _draw_pill_label(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    accent_color: tuple[int, int, int],
    font_scale: float = 0.45,
    min_y: int = 0,
    placed_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int, int, int]:
    """Disegna un'etichetta compatta semitrasparente evitando sovrapposizioni e il banner HUD."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    pad_x, pad_y = 6, 4
    box_w = tw + 2 * pad_x + 4  # +4 per barra accento sinistra
    box_h = th + baseline + 2 * pad_y

    lx1 = max(4, min(w - box_w - 4, int(x)))
    ly1 = max(min_y + 4, min(h - box_h - 4, int(y) - box_h - 2))

    # Sposta verticalmente se si sovrappone a un'etichetta gia' disegnata
    if placed_boxes is not None:
        for _ in range(6):
            cand = (lx1, ly1, lx1 + box_w, ly1 + box_h)
            overlap = any(
                not (cand[2] <= pb[0] or cand[0] >= pb[2] or cand[3] <= pb[1] or cand[1] >= pb[3])
                for pb in placed_boxes
            )
            if not overlap:
                break
            if ly1 + box_h + 3 + box_h < h - 4:
                ly1 += box_h + 3
            elif ly1 - box_h - 3 >= min_y + 4:
                ly1 -= box_h + 3
            else:
                break

    lx2, ly2 = lx1 + box_w, ly1 + box_h
    if ly2 > ly1 and lx2 > lx1:
        roi = canvas[ly1:ly2, lx1:lx2]
        bg = np.full_like(roi, (20, 24, 30), dtype=np.uint8)
        cv2.addWeighted(bg, 0.72, roi, 0.28, 0, roi)
        cv2.rectangle(canvas, (lx1, ly1), (lx1 + 3, ly2), accent_color, -1)
        cv2.putText(
            canvas,
            text,
            (lx1 + 4 + pad_x, ly1 + pad_y + th),
            font,
            font_scale,
            (242, 245, 248),
            1,
            cv2.LINE_AA,
        )
    rect = (lx1, ly1, lx2, ly2)
    if placed_boxes is not None:
        placed_boxes.append(rect)
    return rect


def draw_tracks(
    frame_bgr: np.ndarray,
    tracks: Sequence[TrackedObject],
    min_label_y: int = 0,
) -> np.ndarray:
    """Disegna bounding box puliti (angoli + etichette compatte senza sovrapposizioni)."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    font_scale = max(0.40, min(0.52, w / 2800.0))
    placed: list[tuple[int, int, int, int]] = []

    # Disegna prima gli attori e poi i rifiuti cosi' l'immondizia resta sempre in primo piano
    ordered = sorted(tracks, key=lambda o: (1 if o.is_waste else 0, float(o.conf)))
    for obj in ordered:
        x1, y1, x2, y2 = obj.xyxy
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        if obj.is_waste:
            color = (40, 125, 255)  # arancione-corallo netto per rifiuti
            _draw_corner_box(canvas, x1, y1, x2, y2, color, thickness=2, fill_alpha=0.10)
            lbl = "WASTE" if obj.label.upper() == "WASTE" else obj.label
            tag = f"{lbl} {obj.conf:.0%}"
        else:
            is_person = "person" in obj.label.lower()
            color = (225, 195, 70) if is_person else (175, 165, 130)  # ciano-azzurro per persone, ardesia per veicoli
            _draw_corner_box(canvas, x1, y1, x2, y2, color, thickness=2, fill_alpha=0.0)
            tag = f"{obj.label} #{obj.track_id}" if obj.track_id is not None else obj.label

        _draw_pill_label(
            canvas,
            tag,
            x1,
            y1,
            accent_color=color,
            font_scale=font_scale,
            min_y=min_label_y,
            placed_boxes=placed,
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
    """Disegna HUD professionale compatto (barra superiore semitrasparente, prob bar, stato allarme)."""
    h, w = frame_bgr.shape[:2]
    banner_h = max(48, min(62, int(round(h * 0.065))))
    canvas = draw_tracks(frame_bgr, tracks, min_label_y=banner_h)

    # Banner superiore semitrasparente scuro
    overlay = canvas[:banner_h, :].copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (16, 20, 26), -1)
    cv2.addWeighted(overlay, 0.80, canvas[:banner_h, :], 0.20, 0, canvas[:banner_h, :])

    is_alarm = (onset is not None) or (last_prob is not None and last_prob >= threshold)
    accent_line = (50, 60, 235) if is_alarm else (80, 195, 120)
    cv2.line(canvas, (0, banner_h - 1), (w, banner_h - 1), accent_line, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    fs_main = max(0.46, min(0.62, w / 2200.0))
    fs_sub = max(0.40, min(0.52, w / 2600.0))
    y_mid = banner_h // 2 + 6

    # Sinistra: timestamp + punteggio chunk pulito
    if last_prob is None:
        left_txt = f"t={timestamp_sec:5.1f}s   |   in attesa chunk ({config.CLIP_SEC:.1f}s)"
        prob_val = 0.0
    else:
        c0, c1 = chunk_range or (0.0, 0.0)
        left_txt = f"t={timestamp_sec:5.1f}s   |   chunk {c0:.1f}-{c1:.1f}s   |   P={last_prob:.2f} (thr {threshold:.2f})"
        prob_val = max(0.0, min(1.0, last_prob))
    cv2.putText(canvas, left_txt, (16, y_mid), font, fs_main, (238, 242, 246), 1, cv2.LINE_AA)

    # Destra: badge stato + barra probabilita' compatta
    status_txt = f"DUMPING @{onset}s" if onset is not None else "NORMAL"
    status_bg = (45, 50, 220) if onset is not None else (55, 155, 90)
    (stw, sth), _ = cv2.getTextSize(status_txt, font, fs_sub, 2)
    pill_w = stw + 20
    pill_h = max(24, sth + 12)
    px2 = w - 14
    px1 = px2 - pill_w
    py1 = (banner_h - pill_h) // 2
    py2 = py1 + pill_h
    cv2.rectangle(canvas, (px1, py1), (px2, py2), status_bg, -1)
    cv2.putText(canvas, status_txt, (px1 + 10, py2 - 7), font, fs_sub, (255, 255, 255), 2, cv2.LINE_AA)

    bar_w = min(200, max(90, w // 6))
    bx2 = px1 - 14
    bx1 = bx2 - bar_w
    by1 = banner_h // 2 - 6
    by2 = banner_h // 2 + 6
    if bx1 > int(w * 0.48):
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (55, 62, 74), -1)
        fill_col = (50, 65, 235) if prob_val >= threshold else (80, 195, 120)
        cv2.rectangle(canvas, (bx1, by1), (bx1 + int(bar_w * prob_val), by2), fill_col, -1)
        tx = bx1 + int(bar_w * max(0.0, min(1.0, threshold)))
        cv2.line(canvas, (tx, by1 - 3), (tx, by2 + 3), (255, 255, 255), 2)

    return canvas
