# Rilevazione causale dell'abbandono illecito di rifiuti in streaming

**Progetto di Artificial Vision — MIVIA-IWDD-500** (UNISA DIEM / MIVIA)
**Autori:** Manu, Raffi, Fabio  ·  **Repository:** `artificial-vision-iwdd` (branch `ManuBranch`)

> **Come usare questo documento.** È uno scheletro di relazione: ogni sezione contiene un testo breve già utilizzabile, i numeri verificati (tutti tratti da [EXPERIMENTS.md](../EXPERIMENTS.md)) e le figure pronte in [`assets/figures/`](assets/figures). Le note in *corsivo tra parentesi* sono suggerimenti su cosa approfondire. Video di presentazione e di test: sezione 7.

**Risultato in una riga:** il modello finale **E30** raggiunge **F1 = 0.828** su `dataset/val/` (100 video fuori distribuzione), **Delay medio 1.61 s**, **1.16 GiB** di VRAM (limite 2.0 GiB), in modo **100% causale e offline**.

---

## 1. Introduzione e problema

**Obiettivo.** Dato un flusso video di videosorveglianza da camera fissa, individuare **l'istante (in secondi interi)** in cui una persona abbandona illecitamente dei rifiuti, **senza mai guardare il futuro** (Online Action Detection).

| Aspetto | Specifica del benchmark |
|---|---|
| Input | video `.mp4` a 6–60 fps, da 320×240 a 1920×1080, giorno e notte |
| Output | un solo intero (secondo di onset) oppure file vuoto (nessun abbandono) |
| Detection valida | onset predetto `p` con `g − 5 s ≤ p ≤ g + 10 s` (`g` = istante reale) |
| Metrica primaria | **F1-score**; spareggio sul **Delay** medio `D` |
| Vincolo risorse | picco GPU **≤ 2.0 GiB** (`M_norm = max(0, M/2 − 1) = 0`) |
| Vincoli di esecuzione | inferenza **causale** (streaming) e **100% offline** (nessun download a runtime) |
| Tipologie | *dynamic dumping* (abbandono in movimento) e *static dumping* (da fermo) |

*(Suggerimento: una figura/foto di esempio dal dataset per mostrare la difficoltà — oggetti piccoli, traffico, notte/IR.)*

---

## 2. Dataset e metodologia anti-leakage

- **Dati:** 400 video in `dataset/train/`, 100 video in `dataset/val/` (distribuzione diversa: è il nostro proxy del test privato).
- **Protocollo:** tutte le scelte (architetture, soglie, pesi, iperparametri) sono fatte con una **5-fold cross-validation stratificata** (per tipo di evento e momento della giornata) sui soli 400 video di `train/`, usando le predizioni *out-of-fold* (OOF). `dataset/val/` viene usato **una sola volta**, alla fine, per verificare la scelta.
- **Perché conta:** nelle prime fasi soglie scelte guardando `val/` si sono rivelate overfit (es. `E02-A3`: F1 0.683 su `val/` ma 0.533 sull'holdout interno). Il protocollo OOF ha eliminato questo rischio.
- **Campionamento temporale:** clip da **16 frame a 5 fps = 3.2 s**, chunk sequenziali senza sovrapposizione (`k = 1`); la decisione sul chunk corrente usa solo passato e presente.

*(Suggerimento: un piccolo schema a blocchi del protocollo "5 fold → OOF → selezione → val/ una volta sola".)*

---

## 3. Evoluzione dell'architettura (da CNN 3D a Video Foundation Model)

La storia in quattro fasi (dettaglio numerico nella sezione 5):

1. **Fase 1 — CNN 3D (Kinetics / ImageNet-22K).** `R(2+1)D`, `S3D`, `Swin3D`, `MViT`: baseline `F1 = 0.639`; il salto più grande arriva dal **campionamento dei clip** (S3D v2: +11%) e da ensemble di architetture diverse (trio `Swin3D + S3D + R(2+1)D`: `0.769`).
2. **Fase 2 — Video Transformer pre-addestrati su Something-Something v2.** `VideoMAE-Base` e `V-JEPA 2 ViT-L` modellano l'*interazione mano-oggetto* meglio dei modelli Kinetics. Ricetta di training robusta: 2 stadi (testa, poi fine-tuning selettivo), **LLRD 0.75**, warm-up, **EMA 0.97**, **MixUp 0.2**, label smoothing, *full-train* sui 400 video.
3. **Fase 2b — inferenza potenziata, a costo zero di training.** **Flip-TTA causale + Motion-Zoom 2×** (ritaglio attorno al baricentro del movimento quando il picco supera la soglia 8.0) e **gating luminanza/croma** per camere notturne/IR (`E17`: *night F1* da 0.545 a 0.833).
4. **Fase 3 — coppia complementare.** `V-JEPA 2` (predizione nello spazio latente) + `VideoMAE` (ricostruzione di patch) mediate 50/50 a soglia neutra 0.50 (`E19`): **F1 = 0.800**.

![Progressione dei risultati](assets/figures/fig1_progressione_f1_delay.png)

![VRAM vs F1](assets/figures/fig2_vram_vs_f1.png)

*(Suggerimento: perché SSv2 batte Kinetics per questo compito — il rilascio di un oggetto è un'azione "causale" mano→oggetto, non una scena.)*

---

## 4. Contributo principale: testa OAD causale `CausalLSTRHead` (E30)

**Idea.** `E19` decide chunk per chunk in modo indipendente. `E30` aggiunge una **testa leggera che ragiona sulla storia del video** (solo passato), ispirata a LSTR (*Long- and Short-term Transformer*) per la Online Action Detection.

![Architettura E30](assets/figures/fig3_architettura_e30.png)

| Componente | Funzione |
|---|---|
| Proiezione + fusione (`d = 48`) | porta le feature `1024-d` (V-JEPA 2) e `768-d` (VideoMAE) in uno spazio comune |
| Attenzione causale a lungo termine | ogni chunk "guarda" tutti i chunk precedenti (maschera triangolare) |
| Conv1d causale a breve termine | contesto locale sugli ultimi 3 chunk |
| `Δ₀ = h_t − h_0` | cambiamento semantico rispetto alla scena iniziale (senza usare il timestamp) |
| Residuo `tanh`, zero-init | parte **esattamente** da `E19` e impara solo una correzione limitata |
| Inferenza streaming `step()` | stato per video, equivalente numericamente al `forward` (verificato da unit test) |

**Loss MIL allineata alla metrica ufficiale** (*Video-Level MIL / Hard-Peak Ranking*): BCE per chunk + penalità sul **picco massimo** nei video normali e prima di `g − 5 s` (→ meno falsi allarmi/onset anticipati) + premio al picco dentro la finestra valida `[g − 5, g + 10]` + *ranking* tra picchi di positivi e negativi. Il training ottimizza quindi ciò che `eval.py` misura davvero.

**Costo:** 105k parametri (**422 KiB**), **nessun forward extra** dei backbone (le feature si ricavano dalla stessa passata), VRAM +0.0004 GiB.

![Stabilità tra fold](assets/figures/fig4_stabilita_oof.png)

*(Suggerimento: sottolineare che la deviazione standard tra fold scende da 0.056 a 0.018 — nessun fold sotto 0.763 — indice di generalizzazione migliore sul test privato.)*

---

## 5. Risultati sperimentali

**Dieci esperimenti chiave** — metriche ufficiali `eval.py --strict` su `dataset/val/` (100 video):

| Fase | Run | Modello / novità | F1 | P / R | Delay D | FA /50 | VRAM |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | `E01` | `R(2+1)D-18` baseline | 0.639 | 0.660 / 0.620 | 1.97 s | 7 | 0.19 GiB |
| 1 | `E04` | `S3D` v2 (nuovo campionamento) | 0.653 | 0.689 / 0.620 | 2.00 s | 6 | 0.11 GiB |
| 1 | `E05` | Ensemble `S3D + R(2+1)D` | 0.701 | 0.723 / 0.680 | 2.41 s | 6 | 0.24 GiB |
| 1 | `E10` | Trio `Swin3D + S3D + R(2+1)D` | 0.769 | 0.854 / 0.700 | 2.26 s | 3 | 0.93 GiB |
| 2 | `E13` | `VideoMAE-Base` SSv2 | 0.673 | 0.632 / 0.720 | 2.72 s | 14 | 0.38 GiB |
| 2 | `E15` | `VideoMAE-v4` (LLRD+EMA) + TTA/Zoom | 0.769 | 0.741 / 0.800 | 2.35 s | 9 | 0.52 GiB |
| 2 | `E17` | `VideoMAE-v4` + gating notte/IR | 0.788 | 0.759 / 0.820 | 2.32 s | 9 | 0.52 GiB |
| 2 | `E19` | `V-JEPA 2 ViT-L` + TTA/Zoom 0.35 | 0.784 | 0.769 / 0.800 | 2.35 s | 7 | 0.99 GiB |
| 3 | `E19` | **Coppia** `V-JEPA 2 + VideoMAE-v4` @0.50 | 0.800 | 0.800 / 0.800 | 2.23 s | 5 | 1.16 GiB |
| 4 | **`E30`** | **Coppia + `CausalLSTRHead`** @0.65 | **0.828** | **0.837 / 0.820** | **1.61 s** | **4** | 1.16 GiB |

**Breakdown del modello finale (E30, `val/`):** `TP=41, TN=46, FP=8, FN=9`; *early/FA/missed/late* = 4/4/5/0; recall *static/dynamic* = 0.760/**0.880**; F1 *day/night/low-light* = 0.818/**0.909**/**1.000**.

![Matrice di confusione e breakdown](assets/figures/fig6_confusione_breakdown_e30.png)

**Varianti dello stesso E30 su `val/`** (tutte ≥ 0.800): `LSTR @0.65` → **0.8283** (D 1.61 s) · blend 50/50 con E19 `@0.45` → 0.8155 (D 1.52 s, solo 3 missed) · blend `@0.50` → 0.8000 (D 1.73 s).

---

## 6. Ablation study e scelte scartate

Ogni idea è stata verificata con lo stesso protocollo (OOF prima, `val/` dopo). Quelle **non** adottate sono parte del risultato scientifico:

| Idea | Esito | Perché |
|---|---|---|
| Gating YOLO / Crop-Tube (`E02`, `E09`) | F1 0.51–0.65 | senza box annotati le etichette dei tubi sono rumorose; il massimo su più attori fa esplodere i falsi allarmi |
| Chunk sovrapposti (`E06`, `E21`) | OOF 0.762 < 0.778 | riducono il Delay ma aumentano le occasioni di falso positivo |
| Distillazione + 3 classi (`E20`) | OOF 0.789, `val/` 0.750 | migliora OOF ma sposta la soglia a 0.35 e riduce la diversità fuori distribuzione |
| Backbone solo-immagine (`E28` DINOv2, `E29` SigLIP) | F1 fold 0: 0.648 / 0.676 | senza pre-training video non catturano la dinamica del rilascio |
| Finestra più lunga a 3 fps (`E25`) | F1 fold 0: 0.667 (−12%) | campionamento troppo rado per un gesto rapido |
| Sottrazione di sfondo (`E24`) | OOF ≤ 0.728 | i video *normali* hanno più variazione di pixel (traffico, passanti) dei positivi |
| Model soup, trio a 3 famiglie, temperature (`E24`) | `val/` 0.788–0.800 | nessun guadagno oltre la coppia `E19` |
| Modelli più grandi (`TimeSformer-HR`, `VideoMAE-L`) | sotto la coppia | costo molto maggiore senza beneficio |

![Ablation](assets/figures/fig5_ablation_scartati.png)

---

## 7. Analisi qualitativa e video

Il modello è stato eseguito in locale (CPU, offline) su cinque video di `dataset/val/`; il video annotato mostra HUD di stato, ROI Motion-Zoom di V-JEPA 2, attori e rifiuti (YOLO-World).

| Test | Video | Scenario | GT onset | Predizione E30 | Picco `p` | Esito | File video |
|---|---|---|---:|---:|---:|---|---|
| 1 | `vid0023` | Dynamic dumping, giorno | `2 s` | **`3 s`** (`+1 s`) | `0.912` | **TP** | [test1_dynamic_dumping_giorno_vid0023.mp4](assets/videos/test1_dynamic_dumping_giorno_vid0023.mp4) |
| 2 | `vid0044` | Static dumping, giorno | `3 s` | *nessuno* | `0.516` | **FN** *(caso d'errore)* | [test2_static_dumping_giorno_vid0044.mp4](assets/videos/test2_static_dumping_giorno_vid0044.mp4) |
| 3 | `vid0084` | Static dumping, notte | `4 s` | **`8 s`** (`+4 s`) | `0.712` | **TP** | [test3_static_dumping_notte_vid0084.mp4](assets/videos/test3_static_dumping_notte_vid0084.mp4) |
| 4 | `vid0040` | Normale, notte | — | *nessuno* | `0.063` | **TN** | [test4_normale_notte_vid0040.mp4](assets/videos/test4_normale_notte_vid0040.mp4) |
| 5 | `vid0005` | Normale, giorno | — | *nessuno* | `0.006` | **TN** | [test5_normale_giorno_vid0005.mp4](assets/videos/test5_normale_giorno_vid0005.mp4) |

> **Nota sui casi:** `vid0023` e `vid0084` mostrano il corretto rilevamento sia di giorno (*dynamic*, errore `+1 s`) sia di notte a bassa illuminazione (*static*, errore `+4 s`, entro `g + 10 s`). `vid0040` e `vid0005` confermano l'assenza di falsi allarmi anche con traffico intenso e passanti (`p ≤ 0.063`). `vid0044` è incluso volutamente come **esempio onesto di errore (FN)**: il modello sale a `0.516` sul chunk `[0.0–3.2 s]` ma resta sotto la soglia `0.65`, illustrando il compromesso tra precisione e recall sugli *static dumping* rapidi.

![Timeline delle probabilità](assets/figures/fig7_timeline_test.png)

![Galleria di frame](assets/figures/fig8_galleria_frame.png)

**Video da includere nella presentazione**

- 🎬 **Presentazione completa (≈ 1 min per i test + slide):** [`assets/videos/presentazione_E30.mp4`](assets/videos/presentazione_E30.mp4)
- 🎬 Test singoli (video annotati, stessa grafica): cartella [`assets/videos/`](assets/videos) (`test1_…` → `test5_…`)
- 🖼️ Slide statiche (PNG 1920×1080): [`assets/slides/`](assets/slides)

<video src="assets/videos/presentazione_E30.mp4" controls width="100%"></video>

*(Suggerimento: commentare un caso riuscito, uno normale senza falsi allarmi e un errore — analizzare gli errori mostra comprensione dei limiti.)*

---

## 8. Conclusioni, limiti e sviluppi futuri

**Conclusioni**

- Da una baseline CNN 3D (**F1 0.639**) al modello finale (**F1 0.828**, Delay 1.61 s) con tutte le scelte validate su 5-fold CV senza leakage.
- Due Video Transformer SSv2 complementari e una **testa OAD causale da 105k parametri** allineata alla metrica ufficiale: meno falsi allarmi, Delay ridotto e varianza tra fold 3.2× minore.
- Sistema 100% causale e offline, **1.16 GiB** di VRAM (sotto il limite di 2.0 GiB), verificato da 81 unit test.

**Limiti**

- `val/` contiene solo 100 video: differenze di 1–2 punti F1 corrispondono a pochi video (intervallo di confidenza OOF ampio).
- Gli *static dumping* restano più difficili (recall 0.760): il rifiuto appare per pochi frame e può essere coperto dall'attore.
- YOLO-World è usato solo per la **visualizzazione**: la decisione è interamente del modello d'azione.

**Sviluppi futuri**

- VLM video quantizzati (es. Qwen2.5-VL, InternVL) oggi fuori dal vincolo di 2 GiB.
- Adattamento a nuove telecamere (domain generalization) e calibrazione online della soglia.
- Annotazione di box sui rifiuti per una localizzazione spaziale supervisionata.

---

## Appendice — Riproducibilità

```powershell
# Inferenza ufficiale (E30 attivato in automatico se i 3 checkpoint sono in weights/)
python test.py --videos dataset/val/videos --results results_e30
python eval.py --labels dataset/val/labels --results results_e30 --strict

# Fallback al campione precedente E19 (F1 0.800)
python test.py --videos dataset/val/videos --results results_e19 --no-oad

# Video annotato di un singolo file (HUD + ROI + YOLO-World)
python debug_video.py --video dataset/val/videos/vid0023.mp4 --yolo-world --yolo-conf 0.18 --out-dir results_debug

# Rigenerare grafici, slide e video di questo documento
python report/tools/make_figures.py
python report/tools/make_assets_from_videos.py
```

| File | Ruolo |
|---|---|
| `weights/vjepa2_vitl_ssv2_v4_full.pt` | backbone A (V-JEPA 2 ViT-L SSv2) |
| `weights/videomae_base_ssv2_v4_llrd_full.pt` | backbone B (VideoMAE-Base SSv2) |
| `weights/lstr_mil_d48_e19.pt` | testa OAD causale (422 KiB) |
| `src/oad_head.py`, `run_oad_cv.py` | testa `CausalLSTRHead`, CV OOF e full-train |
| `EXPERIMENTS.md` | diario completo degli esperimenti `E01–E30` |
