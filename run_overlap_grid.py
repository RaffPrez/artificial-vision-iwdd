"""Chunk SOVRAPPOSTI + persistenza k: griglia stride / k / soglia (FabioBranch).

Idea (ok del prof): con chunk sovrapposti l'allarme scatta solo se k chunk consecutivi
superano la soglia, ma nel .txt si scrive la FINE DEL PRIMO chunk della serie
(regola "floor_end_of_first_chunk_in_streak"): filtra i chunk isolati (scatti precoci)
senza aggiungere ritardo all'onset.

Come funziona:
  1) Estrazione (lenta, una volta sola per split): l'ensemble viene valutato su TUTTE le
     finestre possibili (stride = 1 campione = 1/TARGET_FPS s). Gli score vanno in cache.
  2) Griglia (istantanea): per ogni stride s si prendono le finestre ogni s secondi,
     si applica soglia + persistenza k e si valuta con le funzioni ufficiali di eval.py.

Uso:
  # scelta della configurazione: SOLO sull'holdout (80 video di train/)
  python run_overlap_grid.py --split holdout
  # verifica finale, UNA configurazione, una volta sola:
  python run_overlap_grid.py --split val --stride 1.6 --k 2 --threshold 0.55
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

import config
import eval as ev
from src.dataset import load_video_records, split_records_stratified
from src.model import load_checkpoint
from src.postprocess import OnlineDumpingPostprocessor
from test import _predict_chunk_prob, analyze_video_streaming

RULE = "floor_end_of_first_chunk_in_streak"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_videos(split: str) -> tuple[list[Path], dict[str, Any]]:
    """Restituisce (video, ground truth) per 'holdout' (80 video di train) o 'val'."""
    if split == "holdout":
        recs = load_video_records(config.TRAIN_DIR)
        _, hold = split_records_stratified(recs, holdout_frac=config.HOLDOUT_FRAC, seed=config.SEED)
        gt_all = ev.load_ground_truth(str(config.TRAIN_DIR / "labels"))
        return [r.video_path for r in hold], {r.stem: gt_all[r.stem] for r in hold}
    gt = ev.load_ground_truth(str(config.VAL_DIR / "labels"))
    vids = sorted((config.VAL_DIR / "videos").glob("*.mp4"))
    return vids, {v.stem: gt[v.stem] for v in vids}


def extract_dense(args: argparse.Namespace, split: str) -> dict[str, Any]:
    """Score dell'ensemble su ogni finestra possibile, con cache su disco."""
    cache = args.cache_dir / f"dense_{split}.json"
    if cache.exists():
        print(f"Cache trovata: {cache} (cancellala per ri-estrarre)")
        return json.loads(cache.read_text())

    device = get_device()
    print(f"Device: {device}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    ens = []
    for wp, w in zip(args.weights, args.ens_weights):
        m, meta = load_checkpoint(wp, device=device)
        ens.append((m, meta, w))
    cfg0 = (ens[0][1] or {}).get("config", {})
    target_fps = float(cfg0.get("target_fps", config.TARGET_FPS))
    clip_len = int(cfg0.get("clip_len", config.CLIP_LEN))
    base_step = 1.0 / target_fps

    fwd_times: list[float] = []

    def timed_predict(model, frames, mean_t, std_t, dev):
        t0 = time.perf_counter()
        p = _predict_chunk_prob(model, frames, mean_t, std_t, dev)  # .item() sincronizza
        fwd_times.append(time.perf_counter() - t0)
        return p

    videos, _ = split_videos(split)
    pp = OnlineDumpingPostprocessor(threshold=1.1, persistence_k=1)  # non scatta mai
    out: dict[str, Any] = {"target_fps": target_fps, "clip_len": clip_len, "videos": {}}
    t_all = time.perf_counter()
    for i, vp in enumerate(videos, 1):
        _, decs = analyze_video_streaming(
            video_path=vp, model=None, meta=None, device=device, postprocessor=pp,
            stride_sec=base_step, chunk_predictor=timed_predict, ensemble=ens,
        )
        out["videos"][vp.stem] = [(d.t_start, d.t_end, d.raw_prob) for d in decs]
        if i % 10 == 0 or i == len(videos):
            print(f"  {i}/{len(videos)} video  ({time.perf_counter() - t_all:.0f}s)")

    n_models = len(ens)
    out["ms_per_chunk"] = 1000.0 * sum(fwd_times) / max(1, len(fwd_times) / n_models)
    out["peak_vram_gib"] = (
        torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
    )
    out["device"] = device.type
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    print(f"Salvato {cache}")
    return out


def subsample(chunks: list, n_steps: int, clip_len: int) -> list:
    """Finestre ogni n_steps campioni (equivalente a eseguire test.py con quello stride)."""
    if len(chunks) <= 1:
        return chunks
    idx = list(range(0, len(chunks), n_steps))
    if (len(chunks) - 1 - idx[-1]) >= max(1, clip_len // 3):  # coda finale come in test.py
        idx.append(len(chunks) - 1)
    return [chunks[i] for i in idx]


def score(videos: dict[str, list], gt: dict[str, Any], n_steps: int, clip_len: int,
          k: int, thr: float, write_dir: Path | None = None) -> dict[str, Any]:
    def _run(d: Path) -> dict[str, Any]:
        for stem, ch in videos.items():
            pp = OnlineDumpingPostprocessor(threshold=thr, persistence_k=k, onset_rule=RULE)
            for t0, t1, p in subsample(ch, n_steps, clip_len):
                pp.update(p, t_start=t0, t_end=t1)
                if pp.onset is not None:
                    break
            (d / f"{stem}.txt").write_text("" if pp.onset is None else str(pp.onset))
        evals = [ev.evaluate_video(s, g, str(d), delta_t=5.0, t_max=10.0) for s, g in gt.items()]
        m = ev.compute_metrics(evals, t_max=10.0, m_target=2.0)
        m["by_event_type"] = ev.group_breakdown(evals, "event_type", t_max=10.0, m_target=2.0)
        return m

    if write_dir is not None:
        write_dir.mkdir(parents=True, exist_ok=True)
        return _run(write_dir)
    with tempfile.TemporaryDirectory() as tmp:
        return _run(Path(tmp))


def row(stride: float, k: int, thr: float, m: dict[str, Any], ms_chunk: float) -> dict[str, Any]:
    sc = m.get("status_counts", {})
    bet = m["by_event_type"]
    return {
        "stride": round(stride, 2), "k": k, "conferma_s": round((k - 1) * stride, 2),
        "thr": round(thr, 2), "F1": round(m["f1"], 4), "P": round(m["precision"], 3),
        "R": round(m["recall"], 3),
        "D": None if m["delay_abs_mean"] is None else round(m["delay_abs_mean"], 3),
        "early": sc.get("mislocalized_early", 0), "late": sc.get("mislocalized_late", 0),
        "fa": sc.get("false_alarm", 0), "missed": sc.get("missed", 0),
        "stR": round(bet.get("static dumping", {}).get("recall", 0.0), 3),
        "dyR": round(bet.get("dynamic dumping", {}).get("recall", 0.0), 3),
        "carico_%": round(100 * ms_chunk / (1000 * stride), 1),  # <100% = tempo reale
    }


def ks_for(stride: float, L: float) -> list[int]:
    """k=1 piu' i k con tempo di conferma (k-1)*stride tra ~0.8 e ~2.4 s (e <= L/stride)."""
    ks = {1}
    for k in range(2, 13):
        if 0.8 <= (k - 1) * stride <= 2.4 + 1e-9 and k <= math.floor(L / stride + 1e-9):
            ks.add(k)
    return sorted(ks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["holdout", "val"], default="holdout")
    ap.add_argument("--weights", type=Path, nargs="+",
                    default=[config.WEIGHTS_DIR / "s3d_v2.pt", config.WEIGHTS_DIR / "r2plus1d_v2.pt"])
    ap.add_argument("--ens-weights", type=float, nargs="+", default=[0.6, 0.4])
    ap.add_argument("--strides", type=float, nargs="+", default=list(config.OVERLAP_STRIDES))
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[round(0.30 + 0.05 * i, 2) for i in range(11)])
    ap.add_argument("--stride", type=float, help="(solo val) stride scelto sull'holdout")
    ap.add_argument("--k", type=int, help="(solo val) k scelto sull'holdout")
    ap.add_argument("--threshold", type=float, help="(solo val) soglia scelta sull'holdout")
    ap.add_argument("--cache-dir", type=Path, default=Path("results/overlap_cache"))
    args = ap.parse_args()
    assert len(args.weights) == len(args.ens_weights), "--weights e --ens-weights: stessa lunghezza"

    dense = extract_dense(args, args.split)
    _, gt = split_videos(args.split)
    fps, clip_len = dense["target_fps"], dense["clip_len"]
    L = clip_len / fps
    ms_chunk = dense["ms_per_chunk"]
    vram = dense.get("peak_vram_gib")
    print(f"\nTempo medio per chunk (tutti i modelli): {ms_chunk:.1f} ms su {dense['device']}"
          + (f" | picco VRAM {vram:.3f} GiB" if vram is not None else " | VRAM: misurare su CUDA"))

    if args.split == "val":
        if None in (args.stride, args.k, args.threshold):
            raise SystemExit("Su val si valuta UNA sola configurazione: passa --stride --k --threshold "
                             "scelti sull'holdout.")
        n = max(1, round(args.stride * fps))
        out_dir = Path("results") / f"val_overlap_s{args.stride}_k{args.k}_t{args.threshold}"
        m = score(dense["videos"], gt, n, clip_len, args.k, args.threshold, write_dir=out_dir)
        r = row(n / fps, args.k, args.threshold, m, ms_chunk)
        print("\nVAL:", "  ".join(f"{k}={v}" for k, v in r.items()))
        print(f"File .txt in {out_dir} -> controllo ufficiale:\n"
              f"  python eval.py --labels dataset/val/labels --results {out_dir} --strict")
        return

    rows = []
    for s in args.strides:
        n = max(1, round(s * fps))
        s_eff = n / fps
        for k in ks_for(s_eff, L):
            for thr in args.thresholds:
                m = score(dense["videos"], gt, n, clip_len, k, thr)
                rows.append(row(s_eff, k, thr, m, ms_chunk))

    rows.sort(key=lambda r: (-r["F1"], r["D"] if r["D"] is not None else 99))
    out_csv = Path("results") / "overlap_grid_holdout.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    cols = list(rows[0].keys())
    print("\n=== MIGLIORE PER OGNI STRIDE (holdout) ===")
    print(" | ".join(cols))
    for s in sorted({r["stride"] for r in rows}, reverse=True):
        best = next(r for r in rows if r["stride"] == s)
        print(" | ".join(str(best[c]) for c in cols))
    print("\n=== TOP 10 COMPLESSIVE (holdout) ===")
    for r in rows[:10]:
        print(" | ".join(str(r[c]) for c in cols))
    print(f"\nGriglia completa: {out_csv}")


if __name__ == "__main__":
    main()
