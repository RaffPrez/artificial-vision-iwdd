"""Parametri condivisi da tutto il progetto (dataset, training, inferenza).

Regola: se cambi un valore qui, avvisa il gruppo e annotalo nel commit.
Legenda: [FISSO] non si tocca | [DATI] scelto dai dati | [ESPERIMENTO] da confrontare
         [DA VERIFICARE] stima iniziale, da controllare guardando i video
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Percorsi (relativi alla root del repo, funzionano su Mac/Windows/Colab)
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"          # sola lettura, mai modificato
TRAIN_DIR = DATASET_DIR / "train"       # train/labels/*.json, train/videos/*.mp4
VAL_DIR = DATASET_DIR / "val"           # = test pubblico: solo controllo finale
WEIGHTS_DIR = ROOT / "weights"          # pesi NON su git (>100 MB)
CACHE_DIR = ROOT / "cache"              # frame pre-decodificati, NON su git

# --------------------------------------------------------------------------- #
# Clip in ingresso al modello
# --------------------------------------------------------------------------- #
CLIP_LEN = 16            # [FISSO] frame per clip, come il pre-training Kinetics
TARGET_FPS = 5           # [DATI] fps minimo nel train = 6 -> 5 va bene per tutti
CLIP_SEC = CLIP_LEN / TARGET_FPS   # = 3.2 s di contesto per clip
IMG_SIZE = 112           # [ESPERIMENTO] confrontare 112 / 160 / 224
IMG_SIZE_OPTIONS = (112, 160, 224)

# Normalizzazione di R2Plus1D_18_Weights.KINETICS400_V1   [FISSO]
MEAN = (0.43216, 0.394666, 0.37645)
STD = (0.22803, 0.22145, 0.216989)

# --------------------------------------------------------------------------- #
# Etichettatura delle clip di training (tempi in secondi, g = onset dal JSON)
# g = "first frame at which the dumping action becomes visible" (PDF progetto)
# Una clip e' identificata dal suo istante di FINE t_end.
# --------------------------------------------------------------------------- #
POS_END_RANGE = (1.5, 5.0)   # [DA VERIFICARE] positiva se t_end in [g+1.5, g+5]
NEG_END_BEFORE = 0.0         # negativa (hard negative) se t_end <= g + 0.0
# tutto il resto dei video positivi e' zona IGNORATA (non usata nel training)

# --------------------------------------------------------------------------- #
# Inferenza causale (test.py) e decisione
# --------------------------------------------------------------------------- #
STRIDE_SEC = 0.5         # [ESPERIMENTO] ogni quanto valutare una nuova finestra
THRESHOLD = 0.5          # [DA TARARE] su split held-out del train, NON su val
PERSISTENCE_K = 2        # [DA TARARE] finestre consecutive >= THRESHOLD
SMOOTH_WINDOWS = 1       # [DA TARARE] media mobile causale (1 = nessuna)

# Onset scritto nel .txt (regola del prof): ultimo secondo del chunk che
# CONFERMA l'allarme -> onset = floor(t_end del chunk k-esimo)
ONSET_RULE = "floor_end_of_confirming_chunk"

# --------------------------------------------------------------------------- #
# Validazione interna
# --------------------------------------------------------------------------- #
HOLDOUT_FRAC = 0.2       # 20% del train per scegliere soglie/epoche
SEED = 42
