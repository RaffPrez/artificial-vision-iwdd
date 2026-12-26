# Illegal Waste Dumping Detection (`MIVIA-IWDD-500`)

Progetto **Artificial Vision** (UNISA DIEM / MIVIA) — rilevazione causale in streaming dell'abbandono illecito di rifiuti da telecamere di videosorveglianza fisse.

## Campione definitivo (`E19-pair-vjzoom-vm-050`)

Configurazione congelata come **default di `test.py`** (100% causale, 100% offline, zero flag extra richiesti):

- **Modello A (50%)**: `V-JEPA 2 ViT-Large SSv2` (`16×256×256`, `weights/vjepa2_vitl_ssv2_v4_full.pt`) con Causal Flip-TTA + Motion-Zoom 2× (`w = 0.25`)
- **Modello B (50%)**: `VideoMAE-Base SSv2 v4` (`16×224×224`, `weights/videomae_base_ssv2_v4_llrd_full.pt`, Full frame)
- **Inferenza**: chunk sequenziali `3.2s` (`16` frame @ `5 fps`), `k = 1`, soglia neutra `0.50`, **`FP16` su CUDA**

### Metriche ufficiali su `dataset/val/` (`eval.py --strict`, 100 video)

| Metrica | Valore |
|---|---|
| **F1-score (primaria)** | **`0.8000`** |
| Precision / Recall | `0.8000` / `0.8000` (`TP=40, TN=45, FP=10, FN=10`) |
| Errori (`early / FA / missed / late`) | `5 / 5 / 5 / 0` |
| Delay medio `D` | `2.225 s` (`D_norm = 0.7775`) |
| Recall `static` / `dynamic` | `0.840` / `0.760` |
| F1 `day` / `night` / `low-light` | `0.787` / **`0.909`** (`R=1.00`) / **`1.000`** |
| Picco GPU VRAM | **`1.158 GiB`** (`M_target = 2.0 GiB`, `M_norm = 0`) |

## Pesi locali richiesti (`weights/`, non su git)

Posiziona entrambi i checkpoint in `weights/`:

- `weights/vjepa2_vitl_ssv2_v4_full.pt`
- `weights/videomae_base_ssv2_v4_llrd_full.pt`

Tutti i checkpoint salvano il campo `hf_config` al loro interno e vengono caricati **100% offline** (nessun download a runtime).

## Installazione e uso ufficiale

```bash
pip install -r requirements.txt

# Inferenza ufficiale (attiva automaticamente il campione E19 in FP16 con TTA+Zoom 0.25 sul 1° modello)
python test.py --videos dataset/val/videos --results results_e19

# Valutazione ufficiale
python eval.py --labels dataset/val/labels --results results_e19 --strict
```

Per forzare la precisione FP32 anche con il campione di default: `--no-fp16`.  
Per usare un modello singolo o un ensemble diverso (es. Trio 3 famiglie `E24b`): passare esplicitamente `--weights ... --ensemble-weights ... --tta-zoom-weight ... --threshold ... --fp16`.

## Struttura del repository

- `test.py` — inferenza causale streaming (auto-rileva `E19` di default)
- `eval.py` — metriche ufficiali MIVIA-IWDD-500 (`--strict`)
- `train.py`, `run_cv.py` — fine-tuning a 2 stadi e cross-validation 5-fold su `dataset/train/`
- `src/` — modelli (`model.py`), dataset (`dataset.py`), post-processing (`postprocess.py`), TTA/Motion-Zoom (`tta_zoom.py`)
- `build_model_soup.py`, `eval_oof_diagnostics.py`, `eval_tta_zoom.py`, `eval_overlap_oof.py` — analisi e ablation OOF
- `EXPERIMENTS.md` — diario completo degli esperimenti (`E01–E25`)
- `tests/` — suite unit test (`python -m unittest discover -s tests -v`)
