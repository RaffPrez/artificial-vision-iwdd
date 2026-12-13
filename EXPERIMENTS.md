# Registro Esperimenti — MIVIA-IWDD-500

Regola: ogni esperimento riporta le metriche ufficiali prodotte da `eval.py --strict` su `dataset/val/` (100 video).

| Run | Fase | Action Model | Detector + Tracker | Config Post-Processing | F1 (val) | P / R | Delay D (s) | Static R / Dynamic R | Early Mis / FA | VRAM (GiB) | Note |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| E01 | v1 | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=False` | 0.6392 | 0.6596 / 0.6200 | 1.968 | 0.520 / 0.720 | 9 / 7 | — | Baseline full-frame 16×112 (`night F1=0.800`) |
| E02-A | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Nessuno | `thr=0.50, k=1, smooth=True` | — | — | — | — | — | — | Test smoothing causale (Step 1A) |
| E02-B | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | `yolov8n + ByteTrack` | `thr=0.50, k=1, smooth=True` | — | — | — | — | — | — | Gating attori zero ri-training (Step 1B) |
| E02-C | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | `yolov8n + ByteTrack` | Tuning `(thr, k)` verificato su holdout | — | — | — | — | — | — | Tuning soglia/persistenza (Step 1C) |
| E02-D | v2a | `r2plus1d_18` (`r2plus1d_v1.pt`) | Confronto Detector × Tracker | Miglior `(thr, k, smooth)` | — | — | — | — | — | — | `yolov8n/s` vs `yolo11n/s`, `ByteTrack` vs `BoT-SORT` (Step 1D) |
| E03 | v1/v2a | `s3d` (`s3d_v1.pt`) | Miglior v2a | Full-frame 16×224 | — | — | — | — | — | — | Confronto risoluzione 224px (Fase 2/4) |
