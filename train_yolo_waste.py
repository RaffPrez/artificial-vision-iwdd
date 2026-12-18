"""Prepara TACO esterno (Zesky665/TACO) in classe unica `waste` e addestra weights/yolo_waste.pt.

Non tocca ne' legge mai `dataset/` (train/ e val/ restano intatti).
Modalita':
  1. Default: scarica `Zesky665/TACO` da HuggingFace, converte in YOLO classe unica `waste`
     (split 85/15 deterministico) e lancia `YOLO(base_model).train(...)`.
  2. Rapida (`--from-hf-weights <repo>`): scarica un `.pt` pubblico gia' addestrato da HF
     (es. `Alope/trash-detection-yolo11n`) e lo copia in `--output`.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any

import torch


def _write_data_yaml(root_dir: Path) -> Path:
    yaml_path = root_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {root_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: ['waste']\n",
        encoding="utf-8",
    )
    return yaml_path


def _prepare_dirs(work_dir: Path) -> tuple[Path, Path, Path, Path]:
    img_tr = work_dir / "images" / "train"
    img_va = work_dir / "images" / "val"
    lbl_tr = work_dir / "labels" / "train"
    lbl_va = work_dir / "labels" / "val"
    for d in (img_tr, img_va, lbl_tr, lbl_va):
        d.mkdir(parents=True, exist_ok=True)
    return img_tr, img_va, lbl_tr, lbl_va


def _convert_coco_to_yolo(extract_dir: Path, work_dir: Path, seed: int) -> Path | None:
    """Cerca eventuali JSON COCO in `extract_dir` e converte in layout YOLO classe unica `waste`."""
    coco_jsons: list[tuple[Path, dict[str, Any]]] = []
    for jp in sorted(extract_dir.rglob("*.json")):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "images" in data and "annotations" in data:
            coco_jsons.append((jp, data))

    if not coco_jsons:
        return None

    # Mappa file presenti su disco per lookup rapido di file_name / basename
    all_imgs_by_rel: dict[str, Path] = {}
    all_imgs_by_name: dict[str, Path] = {}
    for p in extract_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            rel = p.relative_to(extract_dir).as_posix()
            all_imgs_by_rel[rel] = p
            all_imgs_by_name[p.name] = p

    entries: list[tuple[Path, list[str]]] = []
    seen_paths: set[Path] = set()
    for jp, data in coco_jsons:
        ann_by_img: dict[Any, list[dict[str, Any]]] = {}
        for ann in data.get("annotations", []):
            ann_by_img.setdefault(ann.get("image_id"), []).append(ann)

        for im in data.get("images", []):
            fn = str(im.get("file_name", ""))
            cand = jp.parent / fn
            if not cand.is_file():
                cand = all_imgs_by_rel.get(fn) or all_imgs_by_name.get(Path(fn).name)  # type: ignore[assignment]
            if cand is None or not cand.is_file() or cand in seen_paths:
                continue

            iw = float(im.get("width") or 0.0)
            ih = float(im.get("height") or 0.0)
            if iw <= 1.0 or ih <= 1.0:
                continue

            lines: list[str] = []
            for ann in ann_by_img.get(im.get("id"), []):
                bbox = ann.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                x, y, bw, bh = (float(v) for v in bbox)
                if bw < 4.0 or bh < 4.0:
                    continue
                xc = min(max((x + 0.5 * bw) / iw, 0.0), 1.0)
                yc = min(max((y + 0.5 * bh) / ih, 0.0), 1.0)
                wn = min(max(bw / iw, 1e-4), 1.0)
                hn = min(max(bh / ih, 1e-4), 1.0)
                lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

            if lines:
                seen_paths.add(cand)
                entries.append((cand, lines))

    if not entries:
        return None

    rng = random.Random(seed)
    rng.shuffle(entries)
    n_val = max(1, int(round(0.15 * len(entries))))
    img_tr, img_va, lbl_tr, lbl_va = _prepare_dirs(work_dir)

    for idx, (src_img, lines) in enumerate(entries):
        is_val = idx < n_val
        dst_i_dir, dst_l_dir = (img_va, lbl_va) if is_val else (img_tr, lbl_tr)
        stem = f"taco_{idx:05d}"
        shutil.copy2(src_img, dst_i_dir / f"{stem}{src_img.suffix.lower()}")
        (dst_l_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[TACO COCO] Convertite {len(entries)} immagini (train={len(entries) - n_val}, val={n_val}) in {work_dir}")
    return _write_data_yaml(work_dir)


def _convert_hf_dataset_to_yolo(work_dir: Path, seed: int) -> Path:
    """Fallback: carica `Zesky665/TACO` con `datasets` ed esporta immagini+box in YOLO."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Pacchetto `datasets` mancante. Installalo con: pip install datasets huggingface_hub"
        ) from exc

    ds_dict = load_dataset("Zesky665/TACO")
    records: list[tuple[Any, list[str]]] = []
    for split_name in ds_dict:
        ds = ds_dict[split_name]
        for row in ds:
            img = row.get("image")
            if img is None:
                continue
            iw, ih = img.size
            if iw <= 1 or ih <= 1:
                continue

            objs = row.get("objects") or row.get("annotations") or {}
            bboxes = objs.get("bbox") if isinstance(objs, dict) else (
                [o.get("bbox") for o in objs if isinstance(o, dict) and "bbox" in o]
                if isinstance(objs, list)
                else row.get("bboxes", [])
            )
            lines: list[str] = []
            for bbox in bboxes or []:
                if not bbox or len(bbox) != 4:
                    continue
                x, y, bw, bh = (float(v) for v in bbox)
                # Se bbox sembra gia' normalizzato (tutti in [0, 1]) lo scaliamo a pixel prima del controllo
                if bw <= 1.0 and bh <= 1.0 and iw > 20 and ih > 20:
                    x, y, bw, bh = x * iw, y * ih, bw * iw, bh * ih
                if bw < 4.0 or bh < 4.0:
                    continue
                xc = min(max((x + 0.5 * bw) / iw, 0.0), 1.0)
                yc = min(max((y + 0.5 * bh) / ih, 0.0), 1.0)
                wn = min(max(bw / iw, 1e-4), 1.0)
                hn = min(max(bh / ih, 1e-4), 1.0)
                lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

            if lines:
                records.append((img, lines))

    if not records:
        raise RuntimeError("Impossibile estrarre annotazioni valide da Zesky665/TACO.")

    rng = random.Random(seed)
    rng.shuffle(records)
    n_val = max(1, int(round(0.15 * len(records))))
    img_tr, img_va, lbl_tr, lbl_va = _prepare_dirs(work_dir)
    for idx, (img, lines) in enumerate(records):
        is_val = idx < n_val
        dst_i_dir, dst_l_dir = (img_va, lbl_va) if is_val else (img_tr, lbl_tr)
        stem = f"taco_{idx:05d}"
        img.convert("RGB").save(dst_i_dir / f"{stem}.jpg", quality=92)
        (dst_l_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[TACO HF] Esportate {len(records)} immagini (train={len(records) - n_val}, val={n_val}) in {work_dir}")
    return _write_data_yaml(work_dir)


def prepare_taco_yolo_dataset(work_dir: Path, seed: int = 42) -> Path:
    """Prepara `work_dir/data.yaml` (riusa se gia' presente)."""
    work_dir = Path(work_dir)
    existing_yaml = work_dir / "data.yaml"
    if existing_yaml.is_file() and (work_dir / "images" / "train").is_dir():
        print(f"[TACO] Riuso dataset gia' pronto in {work_dir}")
        return existing_yaml

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Pacchetto `huggingface_hub` mancante. Installalo con: pip install huggingface_hub"
        ) from exc

    work_dir.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files("Zesky665/TACO", repo_type="dataset")
    zip_candidates = [f for f in files if f.lower().endswith(".zip")]
    # Preferisci esplicitamente file COCO se presente
    zip_candidates.sort(key=lambda s: (0 if "coco" in s.lower() else 1, s))

    for zf in zip_candidates:
        local_zip = Path(
            hf_hub_download(repo_id="Zesky665/TACO", repo_type="dataset", filename=zf)
        )
        extract_dir = work_dir / "raw_extract"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(local_zip, "r") as z_in:
            z_in.extractall(extract_dir)
        data_yaml = _convert_coco_to_yolo(extract_dir, work_dir, seed=seed)
        if data_yaml is not None:
            return data_yaml

    return _convert_hf_dataset_to_yolo(work_dir, seed=seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Addestra o scarica YOLO-Waste (classe unica waste)")
    p.add_argument("--work-dir", type=Path, default=Path("/content/taco_yolo"))
    p.add_argument("--output", type=Path, default=Path("weights/yolo_waste.pt"))
    p.add_argument("--base-model", type=str, default="yolo11s.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--from-hf-weights", type=str, default=None, help="Repo HF con .pt pubblico gia' addestrato")
    p.add_argument("--hf-filename", type=str, default="best.pt")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.from_hf_weights:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "Pacchetto `huggingface_hub` mancante. Installalo con: pip install huggingface_hub"
            ) from exc
        dl = Path(hf_hub_download(repo_id=args.from_hf_weights, filename=args.hf_filename))
        shutil.copy2(dl, out_path)
        print(f"Pesi YOLO-Waste scaricati da {args.from_hf_weights}/{args.hf_filename} in: {out_path}")
        return

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Pacchetto `ultralytics` mancante. Installalo con: pip install ultralytics"
        ) from exc

    data_yaml = prepare_taco_yolo_dataset(args.work_dir, seed=args.seed)
    device = "0" if torch.cuda.is_available() else "cpu"
    yolo = YOLO(args.base_model)
    yolo.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=str(args.work_dir / "runs"),
        name="yolo_waste",
        exist_ok=True,
        device=device,
        seed=args.seed,
    )
    best_pt = args.work_dir / "runs" / "yolo_waste" / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Checkpoint best.pt non trovato dopo il training: {best_pt}")
    shutil.copy2(best_pt, out_path)
    print(f"Modello YOLO-Waste salvato in: {out_path}")


if __name__ == "__main__":
    main()
