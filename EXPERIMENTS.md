# Registro Esperimenti — MIVIA-IWDD-500

Regola: ogni esperimento riporta le metriche ufficiali prodotte da `eval.py --strict` su `dataset/val/` (100 video).

| Run | Fase | Action Model | Detector + Tracker | Config Post-Processing | F1 (val) | P / R | Delay D (s) | Static R / Dynamic R | Early Mis / FA | VRAM (GiB) | Note |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| E01 | v1 | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=False` | 0.6392 | 0.660 / 0.620 | 1.968 | 0.520 / 0.720 | 9 / 7 | — | Baseline full-frame 16×112 (`night F1=0.800`) |
| E02-A | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=True` | 0.6105 | 0.644 / 0.580 | 2.103 | 0.520 / 0.640 | 9 / 7 | CPU | Smoothing con chunk 3.2s attenua i `dynamic` |
| E02-B | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | `yolov8n + ByteTrack` | `thr=0.50, k=1, smooth=True` | 0.5591 | 0.605 / 0.520 | 1.962 | 0.480 / 0.560 | 9 / 7 | CPU | Gating 0.25 taglia 3 TP dove YOLO manca attore |
| E02-C | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | `yolov8n + ByteTrack` | `thr=0.65, k=1, smooth=False` | **0.6444** | **0.725 / 0.580** | **1.793** | **0.560 / 0.600** | **7 / 3** | CPU | Miglior 1C: alza P a 0.725 e dimezza FA (7→3) |
| E02-D | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Confronto Detector × Tracker | Miglior `(thr, k, smooth)` | — | — | — | — | — | — | Interrotto su Colab (era su CPU al 3° detector) |
| E03 | v1/v2a | `s3d` (`s3d_v1.pt`) | Da confrontare | Full-frame 16×224 | — | — | — | — | — | — | Prossimo step: 4× risoluzione per `static`/piccoli |
