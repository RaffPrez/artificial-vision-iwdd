# Registro Esperimenti — MIVIA-IWDD-500

Regola: ogni esperimento riporta le metriche ufficiali prodotte da `eval.py --strict` su `dataset/val/` (100 video).

| Run | Fase | Action Model | Detector + Tracker | Config Post-Processing | F1 (val) | P / R | Delay D (s) | Static R / Dynamic R | Early Mis / FA | VRAM (GiB) | Note |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| E01 | v1 | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=False` | 0.6392 | 0.660 / 0.620 | 1.968 | 0.520 / 0.720 | 9 / 7 | 0.188 | Baseline full-frame 16×112 (`night F1=0.800`) |
| E02-A | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=True` | 0.6105 | 0.644 / 0.580 | 2.103 | 0.520 / 0.640 | 9 / 7 | 0.188 | Smoothing con chunk 3.2s attenua i `dynamic` |
| E02-A2 | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.60, k=1, smooth=False` | 0.6809 | 0.727 / 0.640 | **1.969** | **0.600 / 0.680** | 7 / 5 | 0.188 | Ottimo compromesso P/R senza YOLO |
| E02-A3 | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.75, k=1, smooth=False` | **0.6824** | **0.829 / 0.580** | 2.172 | 0.560 / 0.600 | **4 / 2** | **0.188** | Miglior F1 finora (+4.3% vs E01), early 9→4, FA 7→2 |
| E02-B | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | `yolov8n + ByteTrack` | `thr=0.50, k=1, smooth=True` | 0.5591 | 0.605 / 0.520 | 1.962 | 0.480 / 0.560 | 9 / 7 | — | Gating 0.25 taglia 3 TP dove YOLO manca attore |
| E02-C | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | `yolov8n + ByteTrack` | `thr=0.65, k=1, smooth=False` | 0.6444 | 0.725 / 0.580 | 1.793 | 0.560 / 0.600 | 7 / 3 | — | Inferiore a `no YOLO` a parità di soglia |
| E02-D | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Confronto Detector × Tracker | Miglior `(thr, k, smooth)` | — | — | — | — | — | — | Da completare su GPU T4 con `ultralytics` |
| E03 | v1 | `s3d` (`s3d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=False` | 0.5421 | 0.509 / 0.580 | **1.379** | 0.480 / 0.680 | 14 / 14 | **0.111** | Full-frame 16×224 (`missed=7`, troppi early da sampling pre-`g`) |
| E03-A | v1 | `s3d` (`s3d_v1.pt`) | Nessuno | `thr=0.60, k=1, smooth=False` | 0.5657 | 0.571 / 0.560 | 1.714 | 0.480 / 0.640 | 12 / 8 | **0.111** | Full-frame 16×224 (`missed=9`, `night F1=0.727`) |
