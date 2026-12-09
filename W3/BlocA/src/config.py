"""Rutes i constants compartides per tot el Bloc A (W3). Mateix estil que W2/src/config.py."""
from pathlib import Path

A_DIR = Path(__file__).resolve().parents[1]               # W3/BlocA
REPO_ROOT = A_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data" / "genres_original"         # àudio (download_data.py)
IMAGES_DIR = REPO_ROOT / "data" / "images_original"       # espectrogrames (download_spectrograms.py)
CACHE_DIR = A_DIR / "cache"                               # no es puja a GitHub
RESULTS_DIR = A_DIR / "results"                           # CSV i gràfiques (sí que es pugen)
W2_SPLIT = REPO_ROOT / "W2" / "results" / "split.json"    # partició de W2: el TEST ha de ser el mateix

SR = 22050
SEED = 42

# Partició: el test es manté com a W2 (15%). Train+validation (85%) es reparteix en K folds.
VAL_SIZE = 0.15
TEST_SIZE = 0.15
N_FOLDS = 5

# Imatges d'espectrograma -> descriptors SIFT densos (graella regular de punts)
SIFT_STEP = 12            # distància (px) entre punts de la graella
SIFT_SIZE = 16            # mida (px) de la zona que descriu cada descriptor
IMAGE_CROP = (0, 0, 0, 0) # (esquerra, dalt, dreta, baix) en px a retallar si la imatge té marges/eixos

# Neteja (idèntica a W1/W2)
EXPECTED_CHANNELS = 1
MIN_DURATION, MAX_DURATION = 25.0, 35.0
RMS_THRESHOLD, VAR_THRESHOLD = 1e-8, 1e-12
