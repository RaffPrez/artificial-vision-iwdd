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
TARGET_FPS = 5           # [ESPERIMENTO] durata chunk: 8 fps -> 2.0 s | 5 -> 3.2 s | 4 -> 4.0 s
TARGET_FPS_OPTIONS = (4, 5, 8)     # (a 8 fps i pochi video a 6 fps avranno frame ripetuti)
CLIP_SEC = CLIP_LEN / TARGET_FPS   # durata L di un chunk (3.2 s con 5 fps)
IMG_SIZE = 112           # [ESPERIMENTO] confrontare 112 / 160 / 224
IMG_SIZE_OPTIONS = (112, 160, 224)

# Normalizzazione di R2Plus1D_18_Weights.KINETICS400_V1   [FISSO]
MEAN = (0.43216, 0.394666, 0.37645)
STD = (0.22803, 0.22145, 0.216989)

# --------------------------------------------------------------------------- #
# Etichettatura delle clip di training (tempi in secondi, g = onset dal JSON)
# g = "first frame at which the dumping action becomes visible" (PDF progetto)
# v2: clip positive centrate attorno all'azione da g in poi (evita 70% pre-g
#     che faceva scattare presto i modelli su chi cammina con la busta).
# --------------------------------------------------------------------------- #
POS_START_BEFORE_G = 0.6 # massimo anticipo rispetto a g (almeno ~80% clip da g in poi)
POS_START_AFTER_G = 1.0  # massimo ritardo inizio clip rispetto a g
POS_MIN_AFTER_G = CLIP_SEC - POS_START_BEFORE_G
NEG_END_BEFORE = 0.5     # negativo (hard negative) se t_end <= g - 0.5 (margine di sicurezza)
MAX_HARD_NEG_PER_POS = 2 # fino a 2 hard negative pre-g nei video positivi lunghi (g >= 8.5s)
# video normal: tutti i chunk negativi

# --------------------------------------------------------------------------- #
# Inferenza causale (test.py) e decisione
# --------------------------------------------------------------------------- #
# Chunk SEQUENZIALI, non sovrapposti (indicazione del prof): ogni frame visto 1 volta
STRIDE_SEC = CLIP_SEC    # [FISSO] stride = durata del chunk
THRESHOLD = 0.5          # [DA TARARE] su split held-out del train, NON su val
PERSISTENCE_K = 1        # [FISSO] con chunk sequenziali ogni chunk in piu' = +CLIP_SEC di ritardo
SMOOTH_PREV = False      # [DA TARARE] True = media prob. con il chunk precedente (se troppi FP)

# Onset scritto nel .txt (regola del prof): ultimo secondo del chunk in cui
# viene rilevata l'azione -> onset = floor(t_end di quel chunk)
ONSET_RULE = "floor_end_of_detecting_chunk"
# Chunk SOVRAPPOSTI (FabioBranch, ok del prof): con stride < CLIP_SEC e PERSISTENCE_K >= 2
# si usa "floor_end_of_first_chunk_in_streak": l'allarme e' confermato dal k-esimo chunk
# consecutivo ma nel .txt va la fine del PRIMO chunk della serie (nessun ritardo extra
# sull'onset). Con k=1 le due regole coincidono. Regola pratica: (k-1)*stride ~ 1-2 s.
OVERLAP_STRIDES = (3.2, 1.6, 1.0, 0.6, 0.4)   # [ESPERIMENTO] multipli di 1/TARGET_FPS

# --------------------------------------------------------------------------- #
# Validazione interna
# --------------------------------------------------------------------------- #
HOLDOUT_FRAC = 0.2       # 20% del train per scegliere soglie/epoche
SEED = 42
