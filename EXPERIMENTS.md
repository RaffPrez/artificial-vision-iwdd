# Registro Esperimenti — MIVIA-IWDD-500

Regola: ogni esperimento riporta le metriche ufficiali prodotte da `eval.py --strict` su `dataset/val/` (100 video). Le tarature di soglia/iperparametri vanno verificate sull'**holdout interno di `train/` (80 video)**, mai scelte solo su `val/`.

| Run | Fase | Action Model | Detector + Tracker | Config Post-Processing | F1 (val) | P / R | Delay D (s) | Static R / Dynamic R | Early / FA / Missed | VRAM (GiB) | Note |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| E01 | v1 | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=False` | 0.6392 | 0.660 / 0.620 | 1.968 | 0.520 / 0.720 | 9 / 7 / 10 | 0.188 | Baseline 16×112 (`night F1=0.800`; **holdout F1=0.7297**) |
| E02-A | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=True` | 0.6105 | 0.644 / 0.580 | 2.103 | 0.520 / 0.640 | 9 / 7 / — | 0.188 | Smoothing con chunk 3.2s penalizza i `dynamic` |
| E02-A2 | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.60, k=1, smooth=False` | 0.6809 | 0.727 / 0.640 | 1.969 | 0.600 / 0.680 | 7 / 5 / 11 | 0.188 | Miglior compromesso su val, ma da tarare solo su holdout |
| E02-A3 | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.80, k=1, smooth=False` | 0.6829 | 0.875 / 0.560 | 2.536 | 0.560 / 0.560 | 2 / 2 / — | 0.188 | **Overfit su val**: su holdout crolla a `F1=0.5333` (scartata) |
| E02-B/C | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | `yolov8n + ByteTrack` | `thr=0.75, k=1, smooth=False` | 0.6506 | 0.818 / 0.540 | 2.037 | 0.520 / 0.560 | 4 / 2 / — | 0.201 | Gating semplice "attore presente" peggiora rispetto a no-YOLO |
| E02-D | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | `yolo11n+BT` / `yolov8n+BoT` | `thr=0.75, k=1, smooth=False` | 0.6506 | 0.818 / 0.540 | 2.037 | 0.520 / 0.560 | 4 / 2 / — | 0.211 / 0.223 | Identici tra loro col gating semplice |
| E03 | v1 | `s3d` (`s3d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=False` | 0.5421 | 0.509 / 0.580 | **1.379** | 0.480 / 0.680 | 14 / 14 / **7** | **0.111** | Colab Pro L4 (224×224): riduce `missed` (10→7) ma alza `early` (14) per clip positive troppo pre-`g` |
| E03-A | v1 | `s3d` (`s3d_v1.pt`) | Nessuno | `thr=0.60, k=1, smooth=False` | 0.5657 | 0.571 / 0.560 | 1.714 | 0.480 / 0.640 | 12 / 8 / 9 | **0.111** | Colab Pro L4 (224×224): `night F1=0.727` |
| E04-r2p1d | v2 | `r2plus1d_18` (`r2plus1d_v2.pt`) | Nessuno | `thr=0.50, k=1, smooth=False` | 0.6458 | 0.674 / 0.620 | 2.419 | **0.600** / 0.640 | **7** / 7 / 11 | 0.188 | Campionamento v2: `stR` +8% (`0.52→0.60`), `early` `9→7`, **`night F1=0.833`** (`R=1.000`); **holdout `thr=0.50` F1=0.6765 (`FA=0`)**, `thr=0.60` F1=0.6250 (su val 0.6977 ma overfit) |
| E04-s3d | v2 | `s3d` (`s3d_v2.pt`) | Nessuno | `thr=0.50, k=1, smooth=False` | 0.6526 | 0.689 / 0.620 | **2.000** | 0.600 / 0.640 | 8 / 6 / 11 | **0.111** | Campionamento v2: +11.0% F1 vs `s3d_v1` (`early 14→8`, `FA 14→6`, `day F1=0.659`; holdout `F1=0.6849`) |
| E05-ens | v2 | **Ensemble** `0.6×s3d_v2 + 0.4×r2plus1d_v2` | Nessuno | `thr=0.50, k=1, smooth=False` | **0.7010** | **0.723 / 0.680** | 2.412 | **0.720** / 0.640 | **6** / **6** / **9** | 0.237 | **Scelto SOLO su holdout (`F1=0.7429`)**: supera `0.70` su val senza overfit (`day=0.698`, `night=0.727`, `low=1.000`) |
