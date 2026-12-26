"""Model Soup (media dei pesi, zero VRAM/latenza extra) + verifica zero-leakage su Fold 0.

Uso (Colab):
    # 1. Check zero-leakage su Fold 0 (solo train/, val/ intoccato!)
    python -u build_model_soup.py --eval-fold0-check --fp16

    # 2. Costruire una Soup dai checkpoint completi (es. v4 + v4b o fold0..4 + full)
    python -u build_model_soup.py \
      --inputs results_cv/vjepa2_vitl_ssv2_v4/fold0.pt results_cv/vjepa2_vitl_ssv2_v4b/fold0.pt \
      --output weights/vjepa2_soup_test.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import torch

import config
import eval as ev
from run_cv import evaluate_pooled, make_stratified_folds
from src.dataset import load_video_records
from src.model import load_checkpoint
from src.tta_zoom import combine_tta_zoom_prob


def average_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Media pesata in float64 dei tensori di `state_dict` preservando i dtype originali."""
    if not state_dicts:
        raise ValueError("Almeno uno state_dict richiesto per average_state_dicts.")
    if weights is None:
        raw_w = [1.0] * len(state_dicts)
    else:
        if len(weights) != len(state_dicts):
            raise ValueError(
                f"weights ({len(weights)}) deve avere la stessa lunghezza di state_dicts ({len(state_dicts)})."
            )
        raw_w = [float(w) for w in weights]
    tot_w = sum(raw_w)
    if tot_w <= 0.0 or any(w < 0.0 for w in raw_w):
        raise ValueError("I pesi della Model Soup devono essere >= 0 con somma > 0.")
    norm_w = [w / tot_w for w in raw_w]

    ref_keys = list(state_dicts[0].keys())
    ref_key_set = set(ref_keys)
    for i, sd in enumerate(state_dicts[1:], 1):
        if set(sd.keys()) != ref_key_set:
            raise ValueError(f"Chiavi state_dict incompatibili al checkpoint index {i}.")

    out: dict[str, torch.Tensor] = {}
    for k in ref_keys:
        t0 = state_dicts[0][k]
        for i, sd in enumerate(state_dicts[1:], 1):
            if sd[k].shape != t0.shape:
                raise ValueError(f"Shape incompatibile per '{k}' al checkpoint index {i}: {sd[k].shape} vs {t0.shape}.")

        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float64, device="cpu")
            for w, sd in zip(norm_w, state_dicts):
                acc += sd[k].detach().to(device="cpu", dtype=torch.float64) * w
            out[k] = acc.to(dtype=t0.dtype)
        elif t0.ndim == 0 and t0.dtype in (torch.int32, torch.int64, torch.int16, torch.uint8):
            val = sum(w * float(sd[k].detach().cpu().item()) for w, sd in zip(norm_w, state_dicts))
            out[k] = torch.tensor(int(round(val)), dtype=t0.dtype)
        else:
            out[k] = t0.detach().cpu().clone()
    return out


def build_soup_checkpoint(
    ckpt_paths: Sequence[Path | str],
    out_path: Path | str,
    weights: Sequence[float] | None = None,
) -> Path:
    """Costruisce e salva un singolo checkpoint `.pt` mediando i pesi di `ckpt_paths`."""
    paths = [Path(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("Almeno un checkpoint richiesto in ckpt_paths.")

    ckpts: list[dict[str, Any]] = []
    sds: list[dict[str, torch.Tensor]] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint mancante: {p}")
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        sds.append(ckpt.pop("state_dict"))
        ckpts.append(ckpt)

    ref = ckpts[0]
    for i, c in enumerate(ckpts[1:], 1):
        for field in ("model_name", "num_classes", "img_size"):
            if c.get(field) != ref.get(field):
                raise ValueError(
                    f"Campo '{field}' incompatibile al checkpoint {paths[i]}: "
                    f"{c.get(field)!r} vs {ref.get(field)!r}."
                )

    raw_w = [1.0] * len(paths) if weights is None else [float(w) for w in weights]
    tot_w = sum(raw_w) or 1.0
    norm_w = [w / tot_w for w in raw_w]

    payload = dict(ref)
    payload["state_dict"] = average_state_dicts(sds, norm_w)
    extra = dict(payload.get("extra") or {})
    extra["soup_sources"] = [str(p) for p in paths]
    extra["soup_weights"] = norm_w
    payload["extra"] = extra

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    return out


def _eval_fold0_check(fp16: bool = False) -> None:
    """Check zero-leakage su Fold 0 (solo modelli fold0.pt che NON hanno mai visto Fold 0)."""
    from eval_ensemble import _extract_model_chunks
    from eval_tta_zoom import _row_day_night, extract_tta_zoom_for_video

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = make_stratified_folds(load_video_records(config.TRAIN_DIR), 5, config.SEED)
    fold0 = folds[0]
    gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
    gt = {r.stem: gt_all[r.stem] for r in fold0}

    def _blend(a: dict[str, list[tuple[float, float, float]]], b: dict[str, list[tuple[float, float, float]]]) -> dict[str, list[tuple[float, float, float]]]:
        return {
            s: [(a[s][i][0], a[s][i][1], 0.5 * a[s][i][2] + 0.5 * b[s][i][2]) for i in range(min(len(a[s]), len(b[s])))]
            for s in sorted(set(a) & set(b))
        }

    def _mk_tz(raw: dict[str, list[list[float]]], wz: float = 0.25) -> dict[str, list[tuple[float, float, float]]]:
        return {
            s: [
                (r[0], r[1], combine_tta_zoom_prob(r[2], r[3], r[4], r[5], zoom_weight=wz, zoom_gate=8.0))
                for r in rows
            ]
            for s, rows in raw.items()
        }

    vm_f0_json = Path("results_cv/videomae_base_ssv2_v4_llrd/oof_fold0.json")
    vm0 = {
        s: [(float(c[0]), float(c[1]), float(c[2])) for c in ch]
        for s, ch in json.loads(vm_f0_json.read_text(encoding="utf-8")).items()
    } if vm_f0_json.is_file() else {}

    vj4_ckpt = Path("results_cv/vjepa2_vitl_ssv2_v4/fold0.pt")
    vj4b_ckpt = Path("results_cv/vjepa2_vitl_ssv2_v4b/fold0.pt")
    vj4_tz_json = Path("results_cv/vjepa2_vitl_ssv2_v4/tta_zoom_fold0.json")
    vj4_tz = _mk_tz(json.loads(vj4_tz_json.read_text(encoding="utf-8")), 0.25) if vj4_tz_json.is_file() else {}

    if vj4_ckpt.is_file() and vj4b_ckpt.is_file():
        print("\n=== MODEL SOUP ZERO-LEAKAGE FOLD 0: V-JEPA 2 (v4 + v4b) ===")
        for label, w_pair in (("50/50", [0.5, 0.5]), ("70/30", [0.7, 0.3])):
            soup_path = Path(f"/tmp/vj_f0_soup_{label.replace('/', '')}.pt")
            build_soup_checkpoint([vj4_ckpt, vj4b_ckpt], soup_path, weights=w_pair)
            m, meta = load_checkpoint(soup_path, device=device, half=fp16)
            m.eval()
            raw: dict[str, list[list[float]]] = {}
            try:
                for i, rec in enumerate(fold0, 1):
                    raw[rec.stem] = extract_tta_zoom_for_video(
                        rec.video_path, m, meta, device, zoom_frac=0.55, min_motion=5.0
                    )
                    if i % 20 == 0 or i == len(fold0):
                        print(f"  [VJ soup {label}] estratti {i}/{len(fold0)} video...")
            finally:
                del m
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            ch_full = {s: [(r[0], r[1], float(r[2])) for r in rows] for s, rows in raw.items()}
            ch_z25 = _mk_tz(raw, 0.25)
            for thr in (0.45, 0.50):
                print(" ", _row_day_night(f"VJ soup {label} Full @{thr:.2f}", evaluate_pooled(ch_full, gt, thr)))
                print(" ", _row_day_night(f"VJ soup {label} Z0.25 @{thr:.2f}", evaluate_pooled(ch_z25, gt, thr)))
            if vm0:
                bl = _blend(ch_z25, vm0)
                for thr in (0.45, 0.50):
                    print(" ", _row_day_night(f"VJ soup {label}[Z]+VM @{thr:.2f}", evaluate_pooled(bl, gt, thr)))
    else:
        print("[SKIP] Checkpoint Fold 0 V-JEPA 2 v4/v4b non entrambi presenti.")

    vm4_ckpt = Path("results_cv/videomae_base_ssv2_v4_llrd/fold0.pt")
    vm3_ckpt = Path("results_cv/videomae_base_ssv2_v3/fold0.pt")
    if vm4_ckpt.is_file() and vm3_ckpt.is_file():
        print("\n=== MODEL SOUP ZERO-LEAKAGE FOLD 0: VideoMAE (v4_llrd + v3) ===")
        soup_path = Path("/tmp/vm_f0_soup_5050.pt")
        build_soup_checkpoint([vm4_ckpt, vm3_ckpt], soup_path, weights=[0.5, 0.5])
        m, meta = load_checkpoint(soup_path, device=device, half=fp16)
        m.eval()
        try:
            vm_soup = _extract_model_chunks([r.video_path for r in fold0], m, meta, device)
        finally:
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()
        for thr in (0.45, 0.50):
            if vm0:
                print(" ", _row_day_night(f"Rif. VM-v4 @{thr:.2f}", evaluate_pooled(vm0, gt, thr)))
            print(" ", _row_day_night(f"VM soup 50/50 @{thr:.2f}", evaluate_pooled(vm_soup, gt, thr)))
        if vj4_tz:
            for thr in (0.45, 0.50):
                if vm0:
                    print(" ", _row_day_night(f"Rif. E19 @{thr:.2f}", evaluate_pooled(_blend(vj4_tz, vm0), gt, thr)))
                print(" ", _row_day_night(f"VJ[Z]+VM soup @{thr:.2f}", evaluate_pooled(_blend(vj4_tz, vm_soup), gt, thr)))
    else:
        print("[SKIP] Checkpoint Fold 0 VideoMAE v4_llrd/v3 non entrambi presenti.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Model Soup (media pesi checkpoint) + check zero-leakage Fold 0")
    p.add_argument("--inputs", type=Path, nargs="+", default=None, help="Checkpoint .pt da mediare")
    p.add_argument("--weights", type=float, nargs="+", default=None, help="Pesi della media (default uguali)")
    p.add_argument("--output", type=Path, default=None, help="Percorso checkpoint soup .pt in uscita")
    p.add_argument("--eval-fold0-check", action="store_true", help="Verifica zero-leakage su Fold 0")
    p.add_argument("--fp16", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.eval_fold0_check:
        _eval_fold0_check(fp16=args.fp16)
        return
    if not args.inputs or args.output is None:
        raise ValueError("Specifica --inputs e --output oppure usa --eval-fold0-check.")
    out = build_soup_checkpoint(args.inputs, args.output, weights=args.weights)
    print(f"Model Soup salvata in: {out} (sorgenti: {len(args.inputs)})")


if __name__ == "__main__":
    main()
