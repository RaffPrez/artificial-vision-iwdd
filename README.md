# Illegal Waste Dumping Detection (`MIVIA-IWDD-500`)

Progetto **Artificial Vision** (UNISA DIEM / MIVIA) — rilevazione causale in streaming dell'abbandono illecito di rifiuti da telecamere di videosorveglianza fisse.

## Campione definitivo (`E30-lstr-mil-d48-065`)

Configurazione congelata come **default di `test.py`** (100% causale, 100% offline, zero flag extra richiesti; fallback automatico a `E19 = 0.8000` se `weights/lstr_mil_d48_e19.pt` non è presente o con `--no-oad`):

- **Modello A (50% base)**: `V-JEPA 2 ViT-Large SSv2` (`16×256×256`, `weights/vjepa2_vitl_ssv2_v4_full.pt`) con Causal Flip-TTA + Motion-Zoom 2× (`w = 0.25`)
- **Modello B (50% base)**: `VideoMAE-Base SSv2 v4` (`16×224×224`, `weights/videomae_base_ssv2_v4_llrd_full.pt`, Full frame)
- **Testa OAD causale**: `CausalLSTRHead` (`LSTR-MIL-d48`, `105k` parametri, `422 KiB`, `weights/lstr_mil_d48_e19.pt`) — cross-attention causale a lungo termine + Conv1d a breve termine + residuo zero-init sulla coppia `E19`, addestrata con MIL/Hard-Peak Ranking Loss su `dataset/train/`
- **Inferenza**: chunk sequenziali `3.2s` (`16` frame @ `5 fps`), `k = 1`, soglia **`0.65`**, **`FP16` su CUDA** (testa OAD in FP32)

### Metriche ufficiali su `dataset/val/` (`eval.py --strict`, 100 video)

| Metrica | Valore |
|---|---|
| **F1-score (primaria)** | **`0.8283`** |
| Precision / Recall | `0.8367` / `0.8200` (`TP=41, TN=46, FP=8, FN=9`) |
| Errori (`early / FA / missed / late`) | `4 / 4 / 5 / 0` |
| Delay medio `D` | **`1.610 s`** (`D_norm = 0.8390`) |
| Recall `static` / `dynamic` | `0.760` / **`0.880`** |
| F1 `day` / `night` / `low-light` | **`0.818`** / **`0.909`** (`R=1.00`) / **`1.000`** |
| Picco GPU VRAM | **`1.158 GiB`** (`M_target = 2.0 GiB`, `M_norm = 0`) |

## Pesi locali richiesti (`weights/`, non su git)

Posiziona i checkpoint in `weights/`:

- `weights/vjepa2_vitl_ssv2_v4_full.pt`
- `weights/videomae_base_ssv2_v4_llrd_full.pt`
- `weights/lstr_mil_d48_e19.pt` (`422 KiB`; se assente o con `--no-oad`, fallback automatico a `E19 = 0.8000` @ `0.50`)

Tutti i checkpoint salvano il campo `hf_config` al loro interno e vengono caricati **100% offline** (nessun download a runtime).

## Installazione e uso ufficiale

```bash
pip install -r requirements.txt

# Inferenza ufficiale (attiva automaticamente il campione E30 in FP16 con TTA+Zoom 0.25 + OAD @0.65)
python test.py --videos dataset/val/videos --results results_e30

# Valutazione ufficiale
python eval.py --labels dataset/val/labels --results results_e30 --strict
```

Per forzare il precedente campione `E19` (`F1 = 0.8000`) senza testa OAD: `--no-oad`.  
Per forzare la precisione FP32 anche con il campione di default: `--no-fp16`.  
Per usare un modello singolo o un ensemble diverso (es. Trio 3 famiglie `E24b`): passare esplicitamente `--weights ... --ensemble-weights ... --tta-zoom-weight ... --threshold ... --fp16`.

## Struttura del repository

- `test.py` — inferenza causale streaming (auto-rileva `E30` di default, fallback automatico a `E19`)
- `eval.py` — metriche ufficiali MIVIA-IWDD-500 (`--strict`)
- `train.py`, `run_cv.py` — fine-tuning a 2 stadi e cross-validation 5-fold su `dataset/train/`
- `run_oad_cv.py` — 5-fold CV OOF e full-train offline di `CausalLSTRHead` (`LSTR-MIL-d48`)
- `src/` — modelli (`model.py`), dataset (`dataset.py`), post-processing (`postprocess.py`), TTA/Motion-Zoom (`tta_zoom.py`), testa OAD causale (`oad_head.py`)
- `build_model_soup.py`, `eval_oof_diagnostics.py`, `eval_tta_zoom.py`, `eval_overlap_oof.py` — analisi e ablation OOF
- `EXPERIMENTS.md` — diario completo degli esperimenti (`E01–E30`)
- `tests/` — suite unit test (`python -m unittest discover -s tests -v`)
