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
| E03 | v1 | `s3d` (`s3d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=False` | 0.5421 | — | — | — | 14 / 14 / **7** | **0.110** | Colab Pro L4 (224×224): riduce `missed` (10→7) ma alza `early` (14) per clip positive troppo pre-`g` (`thr=0.60`: F1 `0.5657`, early 12, FA 8, missed 9) |
| E04 | v2 | `r2plus1d_18` / `s3d` / `mvit_v2_s` | Nessuno | Campionamento v2 (da `g` in poi + più pre-`g`) | — | — | — | — | — | — | Prossimo run su Colab Pro L4 dopo fix `src/dataset.py` |
