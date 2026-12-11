"""Rutes i constants compartides per tot el Bloc C (W3) — Dataset reduït (300 pistes).

Bloc C = pipeline sobre la mostra equilibrada de 300 pistes (100 per gènere: hiphop, pop, rock)
amb partició AGRUPADA PER ARTISTA: cap artista apareix en dos conjunts (train/val/test)."""
import json
from pathlib import Path

C_DIR = Path(__file__).resolve().parents[1]               # W3/BlocC
REPO_ROOT = C_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data" / "fma_subset"              # àudio MP3
CACHE_DIR = C_DIR / "cache"                               # no es puja a GitHub
RESULTS_DIR = C_DIR / "results"                           # CSV i gràfiques
SAMPLE_CSV = RESULTS_DIR / "comparacio" / "sample_300.csv"

METADATA_CANDIDATES = [
    DATA_DIR / "fma_subset_metadata.csv",
    REPO_ROOT / "fma_subset_metadata.csv",
]

SR = 22050
SEED = 42

GENRES = ("hiphop", "pop", "rock")
N_PER_GENRE = 100                                         # 3 gèneres x 100 = 300 pistes
FEATURES = ("mfcc", "mel")
FEATURE_LABEL = {"mfcc": "MFCC (20)", "mel": "Log-mel (40)"}
DEFAULTS = dict(n_fft=512, overlap=0.5, k=1000)

# ---- Escombrat en DUES ETAPES, SENSE K-FOLD (igual que el Bloc A) ----
# Cada configuració s'entrena amb el TRAIN i es mesura a VALIDATION d'una sola partició (la de l'estratègia:
# per artista o aleatòria). El K-fold només es fa servir als classificadors.
# Etapa 1: k FIXA i es proven totes les finestres. Etapa 2: k sobre les TOP_N millors finestres.
# Per què k=1000: results/sweep/justificacio_k_fixa.md (FMA) i W3/BlocA/results/sweep/justificacio_k_fixa.md (GTZAN).
K_FIX = 1000
TOP_N = 5
WINDOW_NFFTS = [128, 256, 512, 1024]
WINDOW_OVERLAPS = [0.25, 0.5, 0.75]
STAGE2_KS = [200, 500, 1000, 2000, 3000]
STRATEGIES = ("artist", "random")           # el sweep i els classificadors es fan per a les dues particions

TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15
SPLIT_NAMES = ("train", "val", "test")
SPLIT_FRACTIONS = (TRAIN_SIZE, VAL_SIZE, TEST_SIZE)
SPLIT_RESTARTS = 300
N_FOLDS = 5

MIN_DURATION, MAX_DURATION = 25.0, 35.0
RMS_THRESHOLD, VAR_THRESHOLD = 1e-8, 1e-12


def out_dir(section, feature=None):
    """Retorna i crea results/<section>/<feature>/."""
    d = RESULTS_DIR / section / (feature or "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
