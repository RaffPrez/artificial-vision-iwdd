"""Pipeline dati read-only, campionamento clip a timestamp reale e augmentation anti-OOD.

Legge dataset/train/ senza modificare i file su disco, campiona esattamente a TARGET_FPS
usando frame_idx / fps (con padding replicando l'ultimo frame per i video corti),
genera clip positive, negative e hard negative pre-evento e gestisce la cache su disco.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

import config


@dataclass(frozen=True)
class VideoRecord:
    """Metadati essenziali di un video annotato."""

    stem: str
    video_path: Path
    is_positive: bool
    onset: float
    duration: float
    fps: float
    event_type: str
    time_of_day: str


@dataclass(frozen=True)
class ClipSample:
    """Singolo campione (video + finestra temporale o modalita' di campionamento)."""

    record: VideoRecord
    label: float
    kind: str  # "pos" | "hard_neg" | "normal"
    fixed_t_start: float | None = None
    class_id: int = 0  # 0=normal, 1=static dumping, 2=dynamic dumping


def _event_type_to_class_id(event_type: str) -> int:
    ev = str(event_type).lower()
    if "static" in ev:
        return 1
    if "dynamic" in ev:
        return 2
    return 0


def load_video_records(split_dir: Path = config.TRAIN_DIR) -> list[VideoRecord]:
    """Carica in sola lettura i JSON di labels/ associandoli ai rispettivi .mp4."""
    labels_dir = split_dir / "labels"
    videos_dir = split_dir / "videos"
    if not labels_dir.is_dir() or not videos_dir.is_dir():
        raise FileNotFoundError(f"Cartelle labels/ o videos/ non trovate in {split_dir}")

    records: list[VideoRecord] = []
    for json_path in sorted(labels_dir.glob("*.json")):
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        stem = json_path.stem
        meta = data.get("metadata", {})
        video_name = meta.get("video_id", f"{stem}.mp4")
        video_path = videos_dir / video_name
        if not video_path.is_file():
            video_path = videos_dir / f"{stem}.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"Video mancante per {json_path.name}: {video_path}")

        is_positive = str(data.get("label", "false")).lower() == "true"
        onset = float(data.get("timestamp", -1))
        duration = float(meta.get("duration", 0.0))
        fps = float(meta.get("frame_rate", 30.0))
        event_type = str(meta.get("event_type", "normal"))
        time_of_day = str(meta.get("time_of_day", "day"))

        records.append(
            VideoRecord(
                stem=stem,
                video_path=video_path,
                is_positive=is_positive,
                onset=onset,
                duration=duration,
                fps=fps,
                event_type=event_type,
                time_of_day=time_of_day,
            )
        )
    if not records:
        raise ValueError(f"Nessun file di annotazione trovato in {labels_dir}")
    return records


def split_records_stratified(
    records: Sequence[VideoRecord],
    holdout_frac: float = config.HOLDOUT_FRAC,
    seed: int = config.SEED,
) -> tuple[list[VideoRecord], list[VideoRecord]]:
    """Divide i video (non le clip) in train e holdout stratificando per evento e ora."""
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError(f"holdout_frac deve essere in (0, 1), ricevuto {holdout_frac}")

    strata: dict[tuple[str, str], list[VideoRecord]] = {}
    for rec in records:
        strata.setdefault((rec.event_type, rec.time_of_day), []).append(rec)

    rng = random.Random(seed)
    train_recs: list[VideoRecord] = []
    val_recs: list[VideoRecord] = []
    for key in sorted(strata):
        group = list(strata[key])
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * holdout_frac))) if len(group) > 1 else 0
        val_recs.extend(group[:n_val])
        train_recs.extend(group[n_val:])

    train_recs.sort(key=lambda r: r.stem)
    val_recs.sort(key=lambda r: r.stem)
    return train_recs, val_recs


def _resolve_fps_and_duration(cap: cv2.VideoCapture, fallback_fps: float, fallback_dur: float) -> tuple[float, float]:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3 or np.isnan(fps):
        fps = fallback_fps if fallback_fps > 1e-3 else 30.0

    n_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    duration = (n_frames / fps) if n_frames > 0 else fallback_dur
    return fps, max(duration, fallback_dur)


def _decode_target_indices(
    video_path: Path,
    target_indices: list[int],
    resize_wh: tuple[int, int] | None = None,
    fallback_fps: float = 30.0,
) -> np.ndarray:
    """Decodifica solo i frame richiesti (in ordine non decrescente) con padding finale."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")

    try:
        fps, _ = _resolve_fps_and_duration(cap, fallback_fps, 0.0)
        first_idx = target_indices[0]
        frame_pos = 0

        # Seek prudente 1 secondo prima per evitare imprecisioni sui keyframe H.264/HEVC
        margin = max(int(round(fps)), 15)
        if first_idx > margin:
            seek_to = first_idx - margin
            cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
            actual_pos = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
            if 0 <= actual_pos <= first_idx:
                frame_pos = actual_pos
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_pos = 0

        frames: list[np.ndarray] = []
        last_rgb: np.ndarray | None = None
        k = 0
        n_targets = len(target_indices)

        while k < n_targets:
            if not cap.grab():
                break

            if frame_pos >= target_indices[k]:
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if resize_wh is not None:
                    rgb = cv2.resize(rgb, resize_wh, interpolation=cv2.INTER_AREA)
                last_rgb = rgb
                while k < n_targets and frame_pos >= target_indices[k]:
                    frames.append(rgb)
                    k += 1

            frame_pos += 1
    finally:
        cap.release()

    if last_rgb is None:
        raise RuntimeError(f"Nessun frame decodificabile in {video_path}")

    # Padding replicando l'ultimo frame disponibile (es. vid0020 da 2.9s)
    while len(frames) < n_targets:
        frames.append(last_rgb)

    return np.stack(frames, axis=0)


def sample_clip_at_fps(
    video_path: Path,
    t_start: float,
    clip_len: int = config.CLIP_LEN,
    target_fps: float = config.TARGET_FPS,
    resize_wh: tuple[int, int] | None = None,
    fallback_fps: float = 30.0,
) -> np.ndarray:
    """Campiona ``clip_len`` frame a ``target_fps`` usando il timestamp reale frame_idx / fps."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")
    try:
        fps, _ = _resolve_fps_and_duration(cap, fallback_fps, 0.0)
    finally:
        cap.release()

    t0 = max(0.0, float(t_start))
    target_indices = [max(0, int(round((t0 + i / target_fps) * fps))) for i in range(clip_len)]
    return _decode_target_indices(
        video_path=video_path,
        target_indices=target_indices,
        resize_wh=resize_wh,
        fallback_fps=fps,
    )


def _ensure_cached_video(
    record: VideoRecord,
    cache_dir: Path,
    target_fps: float,
    cache_size: int,
) -> Path:
    """Pre-decodifica il video a target_fps in cache_dir (fuori da dataset/)."""
    cache_path = cache_dir / f"{record.stem}.npy"
    if cache_path.is_file():
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(record.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video per la cache: {record.video_path}")

    try:
        fps, duration = _resolve_fps_and_duration(cap, record.fps, record.duration)
        n_steps = max(1, int(np.ceil(duration * target_fps)))
        target_indices = [max(0, int(round((i / target_fps) * fps))) for i in range(n_steps)]
    finally:
        cap.release()

    arr = _decode_target_indices(
        video_path=record.video_path,
        target_indices=target_indices,
        resize_wh=(cache_size, cache_size),
        fallback_fps=record.fps,
    )
    tmp_path = cache_path.with_suffix(".tmp.npy")
    np.save(tmp_path, arr)
    tmp_path.replace(cache_path)
    return cache_path


def _sample_t_start(
    sample: ClipSample,
    deterministic: bool,
    rng: random.Random,
    boundary_hard_neg: bool = False,
    clip_sec: float = config.CLIP_SEC,
) -> float:
    """Determina l'istante di inizio t_start (in secondi) in base alle regole di config.py."""
    if sample.fixed_t_start is not None:
        return sample.fixed_t_start

    rec = sample.record
    clip_sec = float(clip_sec)

    if sample.kind == "pos":
        # Clip centrata sull'azione da g in poi (al max POS_START_BEFORE_G prima di g)
        low_start = max(0.0, rec.onset - config.POS_START_BEFORE_G)
        high_start = min(rec.onset + config.POS_START_AFTER_G, max(low_start, rec.duration - 1.0))
        if deterministic:
            return max(low_start, min(rec.onset, high_start))
        return rng.uniform(low_start, high_start)

    if sample.kind == "hard_neg":
        max_end = rec.onset - config.NEG_END_BEFORE
        max_start = max(0.0, max_end - clip_sec)
        if deterministic:
            return 0.5 * max_start
        if boundary_hard_neg and rng.random() < 0.65:
            lo_b = max(0.0, max_start - 4.0)
            return rng.uniform(lo_b, max_start)
        return rng.uniform(0.0, max_start)

    # Video normal
    max_start = max(0.0, rec.duration - clip_sec)
    return 0.5 * max_start if deterministic else rng.uniform(0.0, max_start)


def _build_clip_samples(
    records: Sequence[VideoRecord],
    include_hard_negatives: bool = True,
    is_train: bool = True,
    pos_per_video: int = 1,
    clip_sec: float = config.CLIP_SEC,
) -> list[ClipSample]:
    """Costruisce l'elenco di clip positive, negative e hard negative dai JSON."""
    samples: list[ClipSample] = []
    max_hn = getattr(config, "MAX_HARD_NEG_PER_POS", 2)
    clip_sec = float(clip_sec)
    n_pos_clips = max(1, int(pos_per_video)) if is_train else 1
    for rec in records:
        if rec.is_positive:
            cid = _event_type_to_class_id(rec.event_type) or 1
            for _ in range(n_pos_clips):
                samples.append(ClipSample(record=rec, label=1.0, kind="pos", class_id=cid))
            pre_len = rec.onset - config.NEG_END_BEFORE
            if include_hard_negatives and pre_len >= clip_sec:
                if is_train and pre_len >= 2.5 * clip_sec and max_hn >= 2:
                    # 2 finestre pre-g sui video positivi lunghi (es. g >= 8.5s)
                    samples.append(ClipSample(record=rec, label=0.0, kind="hard_neg", class_id=0))
                    samples.append(ClipSample(record=rec, label=0.0, kind="hard_neg", class_id=0))
                else:
                    samples.append(ClipSample(record=rec, label=0.0, kind="hard_neg", class_id=0))
        else:
            samples.append(ClipSample(record=rec, label=0.0, kind="normal", class_id=0))
    return samples


def lookup_teacher_prob(
    chunks: Sequence[tuple[float, float, float]],
    t_start: float,
    clip_sec: float = config.CLIP_SEC,
) -> float:
    """Restituisce la probabilita' OOF del teacher per una clip [t_start, t_start + clip_sec]."""
    if not chunks:
        return 0.5
    c0 = float(t_start)
    c1 = c0 + float(clip_sec)
    tot_ov = 0.0
    weighted_sum = 0.0
    for ts, te, prob in chunks:
        ov = max(0.0, min(c1, float(te)) - max(c0, float(ts)))
        if ov > 0.0:
            tot_ov += ov
            weighted_sum += ov * float(prob)
    if tot_ov > 1e-6:
        return float(weighted_sum / tot_ov)

    mid = 0.5 * (c0 + c1)
    best = min(chunks, key=lambda c: abs(0.5 * (float(c[0]) + float(c[1])) - mid))
    return float(best[2])


def load_teacher_oof_chunks(
    teacher_dirs: Sequence[Path | str],
    teacher_weights: Sequence[float] | None = None,
    kd_temp: float = 1.0,
    use_tta_zoom: bool = False,
    zoom_weight: float = 0.25,
    zoom_gate: float = 8.0,
) -> dict[str, list[tuple[float, float, float]]]:
    """Carica e combina le probabilita' OOF da una o piu' cartelle CV (zero leakage)."""
    dirs = [Path(d) for d in teacher_dirs]
    if not dirs:
        raise ValueError("Almeno una cartella teacher richiesta in --teacher-dirs.")
    if teacher_weights is not None and len(teacher_weights) != len(dirs):
        raise ValueError(
            f"--teacher-weights ({len(teacher_weights)}) deve avere la stessa lunghezza di --teacher-dirs ({len(dirs)})."
        )

    raw_w = [float(w) for w in teacher_weights] if teacher_weights is not None else [1.0] * len(dirs)
    tot_w = sum(raw_w) or 1.0
    norm_w = [w / tot_w for w in raw_w]
    temp = max(1e-3, float(kd_temp))

    per_teacher: list[dict[str, list[tuple[float, float, float]]]] = []
    for d in dirs:
        feat_file = d / "oof_features.pt"
        tz_jsons = sorted(d.glob("tta_zoom_fold*.json")) if use_tta_zoom else []
        t_map: dict[str, list[tuple[float, float, float]]] = {}
        if tz_jsons:
            from src.tta_zoom import combine_tta_zoom_prob

            for fj in tz_jsons:
                data = json.loads(fj.read_text(encoding="utf-8"))
                for stem, ch in data.items():
                    combined = [
                        (
                            float(c[0]),
                            float(c[1]),
                            float(
                                combine_tta_zoom_prob(
                                    c[2],
                                    c[3],
                                    c[4],
                                    c[5],
                                    zoom_weight=zoom_weight,
                                    zoom_gate=zoom_gate,
                                )
                            ),
                        )
                        for c in ch
                    ]
                    if abs(temp - 1.0) > 1e-6 and combined:
                        p_t = torch.tensor([c[2] for c in combined], dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5)
                        logits = torch.log(p_t / (1.0 - p_t))
                        probs = torch.sigmoid(logits / temp).tolist()
                        t_map[stem] = [(c[0], c[1], float(p)) for c, p in zip(combined, probs)]
                    else:
                        t_map[stem] = combined
        elif feat_file.is_file():
            feat_data = torch.load(feat_file, map_location="cpu", weights_only=False)
            for stem, item in feat_data.items():
                logits = item["base_logits"].reshape(-1).float()
                probs = torch.sigmoid(logits / temp).tolist()
                t_map[stem] = [
                    (float(ts), float(te), float(p))
                    for ts, te, p in zip(item["t_starts"], item["t_ends"], probs)
                ]
        else:
            fold_jsons = sorted(d.glob("oof_fold*.json"))
            if not fold_jsons:
                raise FileNotFoundError(
                    f"Nessun 'oof_features.pt' o 'oof_fold*.json' trovato in {d}."
                )
            for fj in fold_jsons:
                data = json.loads(fj.read_text(encoding="utf-8"))
                for stem, ch in data.items():
                    if abs(temp - 1.0) > 1e-6 and ch:
                        p_t = torch.tensor([float(c[2]) for c in ch], dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5)
                        logits = torch.log(p_t / (1.0 - p_t))
                        probs = torch.sigmoid(logits / temp).tolist()
                        t_map[stem] = [
                            (float(c[0]), float(c[1]), float(p)) for c, p in zip(ch, probs)
                        ]
                    else:
                        t_map[stem] = [(float(c[0]), float(c[1]), float(c[2])) for c in ch]
        per_teacher.append(t_map)

    common_stems = sorted(set.intersection(*(set(m.keys()) for m in per_teacher)))
    blended: dict[str, list[tuple[float, float, float]]] = {}
    for stem in common_stems:
        n = min(len(m[stem]) for m in per_teacher)
        out_chunks: list[tuple[float, float, float]] = []
        ref = per_teacher[0][stem]
        for i in range(n):
            p_mix = sum(w * m[stem][i][2] for w, m in zip(norm_w, per_teacher))
            out_chunks.append((ref[i][0], ref[i][1], float(p_mix)))
        blended[stem] = out_chunks
    return blended


class IWDDClipDataset(Dataset):
    """Dataset PyTorch per clip 16xHxW da MIVIA-IWDD-500 (solo lettura)."""

    def __init__(
        self,
        records: Sequence[VideoRecord],
        img_size: int = config.IMG_SIZE,
        clip_len: int = config.CLIP_LEN,
        target_fps: float = config.TARGET_FPS,
        mean: Sequence[float] = config.MEAN,
        std: Sequence[float] = config.STD,
        is_train: bool = True,
        use_cache: bool = False,
        cache_dir: Path | None = None,
        seed: int = config.SEED,
        pos_per_video: int = 1,
        teacher_chunks: dict[str, list[tuple[float, float, float]]] | None = None,
        kd_alpha: float = 0.0,
        balanced_night_aug: bool = False,
        num_classes: int = 1,
        motion_crop_prob: float = 0.0,
        motion_crop_frac: float = 0.55,
        boundary_hard_neg: bool = False,
    ) -> None:
        self.img_size = int(img_size)
        self.clip_len = int(clip_len)
        self.target_fps = float(target_fps)
        self.clip_sec = float(self.clip_len) / float(self.target_fps)
        self.samples = _build_clip_samples(
            records,
            include_hard_negatives=True,
            is_train=is_train,
            pos_per_video=pos_per_video,
            clip_sec=self.clip_sec,
        )
        self.num_classes = int(num_classes)
        self.motion_crop_prob = float(motion_crop_prob)
        self.motion_crop_frac = float(motion_crop_frac)
        self.boundary_hard_neg = bool(boundary_hard_neg)
        self.is_train = is_train
        self.rng = random.Random(seed)
        self.teacher_chunks = teacher_chunks
        self.kd_alpha = float(kd_alpha)
        self.balanced_night_aug = bool(balanced_night_aug)

        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1)

        # Dimensione di appoggio leggermente piu' grande in training per RandomResizedCrop
        self.decode_size = max(self.img_size, int(round(self.img_size * 1.15))) if is_train else self.img_size

        self.cache_dir: Path | None = None
        if use_cache:
            base_cache = Path(cache_dir) if cache_dir is not None else config.CACHE_DIR
            root_cache = base_cache / f"fps{self.target_fps:g}_s{self.decode_size}"
            self.cache_dir = root_cache
            for rec in records:
                _ensure_cached_video(rec, root_cache, self.target_fps, self.decode_size)

        if is_train:
            self.spatial_tf = v2.Compose(
                [
                    v2.RandomResizedCrop(
                        (self.img_size, self.img_size), scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True
                    ),
                    v2.RandomHorizontalFlip(p=0.5),
                    v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.04),
                ]
            )
            self.grayscale_tf = v2.RandomGrayscale(p=1.0)
        else:
            self.spatial_tf = v2.Resize((self.img_size, self.img_size), antialias=True)
            self.grayscale_tf = None

    def __len__(self) -> int:
        return len(self.samples)

    def _load_clip_array(self, rec: VideoRecord, t_start: float) -> np.ndarray:
        if self.cache_dir is not None:
            arr = np.load(self.cache_dir / f"{rec.stem}.npy", mmap_mode="r")
            start_idx = max(0, int(round(t_start * self.target_fps)))
            end_idx = start_idx + self.clip_len
            if end_idx <= len(arr):
                return np.array(arr[start_idx:end_idx], copy=True)
            avail = np.array(arr[min(start_idx, len(arr) - 1) :], copy=True)
            pad_n = self.clip_len - len(avail)
            pad = np.repeat(avail[-1:], pad_n, axis=0)
            return np.concatenate([avail, pad], axis=0)

        return sample_clip_at_fps(
            video_path=rec.video_path,
            t_start=t_start,
            clip_len=self.clip_len,
            target_fps=self.target_fps,
            resize_wh=(self.decode_size, self.decode_size),
            fallback_fps=rec.fps,
        )

    def _apply_low_light_aug(self, clip_01: torch.Tensor, sample: ClipSample) -> torch.Tensor:
        """Simula scene notturne/low-light (bilanciata se balanced_night_aug=True)."""
        is_day = sample.record.time_of_day.lower() == "day"
        if self.balanced_night_aug:
            p_night = 0.25 if is_day else 0.10
        else:
            is_day_neg = (sample.label == 0.0) and is_day
            p_night = 0.35 if is_day_neg else 0.10
        if self.rng.random() < p_night:
            gamma = self.rng.uniform(1.5, 2.5)
            gain = self.rng.uniform(0.55, 0.85)
            clip_01 = torch.clamp(clip_01, 0.0, 1.0).pow(gamma) * gain
            if self.grayscale_tf is not None and self.rng.random() < 0.35:
                clip_01 = self.grayscale_tf(clip_01)
        return clip_01

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        t_start = _sample_t_start(
            sample,
            deterministic=not self.is_train,
            rng=self.rng,
            boundary_hard_neg=self.boundary_hard_neg,
            clip_sec=self.clip_sec,
        )
        clip_np = self._load_clip_array(sample.record, t_start)

        if self.is_train and self.motion_crop_prob > 0.0 and self.rng.random() < self.motion_crop_prob:
            from src.tta_zoom import compute_motion_crop_box, crop_and_resize_clip

            frames_list = [clip_np[i] for i in range(len(clip_np))]
            box, peak = compute_motion_crop_box(
                frames_list, zoom_frac=self.motion_crop_frac, min_motion=5.0
            )
            if peak >= 5.0:
                cropped = crop_and_resize_clip(frames_list, box, img_size=self.decode_size)
                clip_np = np.stack(cropped, axis=0)

        # (T, H, W, 3) uint8 -> (T, 3, H, W) uint8 per transforms.v2 coerente sui 16 frame
        clip_t = torch.from_numpy(clip_np).permute(0, 3, 1, 2).contiguous()
        clip_t = self.spatial_tf(clip_t)
        clip_01 = clip_t.float().div_(255.0)

        if self.is_train:
            clip_01 = self._apply_low_light_aug(clip_01, sample)

        # (T, 3, H, W) -> (3, T, H, W) e normalizzazione Kinetics-400
        clip_cthw = clip_01.permute(1, 0, 2, 3).contiguous()
        clip_norm = (clip_cthw - self.mean) / self.std

        p_teacher: float | None = None
        if (
            self.is_train
            and self.teacher_chunks is not None
            and self.kd_alpha > 0.0
            and sample.record.stem in self.teacher_chunks
        ):
            p_teacher = lookup_teacher_prob(
                self.teacher_chunks[sample.record.stem],
                t_start,
                clip_sec=self.clip_len / self.target_fps,
            )

        if self.num_classes == 3:
            y = [0.0, 0.0, 0.0]
            y[int(sample.class_id)] = 1.0
            if p_teacher is not None:
                if sample.class_id == 1:
                    y_t = [1.0 - p_teacher, p_teacher, 0.0]
                elif sample.class_id == 2:
                    y_t = [1.0 - p_teacher, 0.0, p_teacher]
                else:
                    y_t = [1.0 - p_teacher, 0.5 * p_teacher, 0.5 * p_teacher]
                a = self.kd_alpha
                y = [(1.0 - a) * y[i] + a * y_t[i] for i in range(3)]
            return clip_norm, torch.tensor(y, dtype=torch.float32)

        target_val = float(sample.label)
        if p_teacher is not None:
            target_val = (1.0 - self.kd_alpha) * target_val + self.kd_alpha * p_teacher
        label_t = torch.tensor(target_val, dtype=torch.float32)
        return clip_norm, label_t


def _limit_records_balanced(
    records: Sequence[VideoRecord], max_videos: int, seed: int
) -> list[VideoRecord]:
    """Seleziona un sottoinsieme bilanciato positivi/negativi per prove rapide."""
    if max_videos <= 0 or max_videos >= len(records):
        return list(records)
    rng = random.Random(seed)
    pos = [r for r in records if r.is_positive]
    neg = [r for r in records if not r.is_positive]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos = min(len(pos), max_videos // 2)
    n_neg = min(len(neg), max_videos - n_pos)
    subset = pos[:n_pos] + neg[:n_neg]
    subset.sort(key=lambda r: r.stem)
    return subset


def build_dataloaders(
    batch_size: int = 16,
    img_size: int = config.IMG_SIZE,
    num_workers: int = 2,
    seed: int = config.SEED,
    holdout_frac: float = config.HOLDOUT_FRAC,
    use_cache: bool = False,
    mean: Sequence[float] = config.MEAN,
    std: Sequence[float] = config.STD,
    max_videos: int | None = None,
    cache_dir: Path | None = None,
    pos_per_video: int = 1,
    teacher_chunks: dict[str, list[tuple[float, float, float]]] | None = None,
    kd_alpha: float = 0.0,
    balanced_night_aug: bool = False,
    num_classes: int = 1,
    motion_crop_prob: float = 0.0,
    motion_crop_frac: float = 0.55,
    boundary_hard_neg: bool = False,
    target_fps: float = config.TARGET_FPS,
) -> tuple[DataLoader, DataLoader]:
    """Costruisce train_loader e val_loader dallo split interno di dataset/train/."""
    records = load_video_records(config.TRAIN_DIR)
    if max_videos is not None:
        records = _limit_records_balanced(records, max_videos=max_videos, seed=seed)
    train_recs, val_recs = split_records_stratified(records, holdout_frac=holdout_frac, seed=seed)

    train_ds = IWDDClipDataset(
        records=train_recs,
        img_size=img_size,
        target_fps=target_fps,
        mean=mean,
        std=std,
        is_train=True,
        use_cache=use_cache,
        cache_dir=cache_dir,
        seed=seed,
        pos_per_video=pos_per_video,
        teacher_chunks=teacher_chunks,
        kd_alpha=kd_alpha,
        balanced_night_aug=balanced_night_aug,
        num_classes=num_classes,
        motion_crop_prob=motion_crop_prob,
        motion_crop_frac=motion_crop_frac,
        boundary_hard_neg=boundary_hard_neg,
    )
    val_ds = IWDDClipDataset(
        records=val_recs,
        img_size=img_size,
        target_fps=target_fps,
        mean=mean,
        std=std,
        is_train=False,
        use_cache=use_cache,
        cache_dir=cache_dir,
        num_classes=num_classes,
        seed=seed,
    )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader
