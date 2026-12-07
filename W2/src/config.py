"""Rutes i constants compartides per tot W2."""
from pathlib import Path

W2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = W2_DIR.parent
DATA_DIR = REPO_ROOT / "data" / "genres_original"      # àudio (download_data.py)
IMAGES_DIR = REPO_ROOT / "data" / "images_original"    # espectrogrames (download_spectrograms.py)
CACHE_DIR = W2_DIR / "cache"                           # no es puja a GitHub
RESULTS_DIR = W2_DIR / "results"                       # CSV i gràfiques (sí que es pugen)

SR = 22050
SEED = 42

# Partició fixa: train / validation / test
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Neteja
EXPECTED_CHANNELS = 1
MIN_DURATION, MAX_DURATION = 25.0, 35.0
RMS_THRESHOLD, VAR_THRESHOLD = 1e-8, 1e-12
