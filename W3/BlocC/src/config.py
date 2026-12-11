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
DEFAULT_KS = {"mfcc": [200, 500, 1000, 2000], "mel": [200, 500, 1000, 2000]}
DEFAULTS = dict(n_fft=512, overlap=0.5, k=500)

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
