"""Rutes i constants compartides pel Bloc A (W3)."""
from pathlib import Path

A_DIR = Path(__file__).resolve().parents[1]            # W3/BlocA
W3_DIR = A_DIR.parent                                  # W3
REPO_ROOT = W3_DIR.parent
DATA_DIR = REPO_ROOT / "data" / "genres_original"      # àudio (download_data.py)
IMAGES_DIR = REPO_ROOT / "data" / "images_original"    # espectrogrames (download_spectrograms.py)
CACHE_DIR = A_DIR / "cache"                            # no es puja a GitHub
RESULTS_DIR = A_DIR / "results"                        # CSV i gràfiques (sí que es pugen)
W2_SPLIT = REPO_ROOT / "W2" / "results" / "split.json"  # partició de W2: el TEST ha de ser el mateix

SR = 22050
SEED = 42
N_FOLDS = 5            # K-fold sobre train+validation (el test no es toca)
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Neteja (idèntica a W1/W2)
EXPECTED_CHANNELS = 1
MIN_DURATION, MAX_DURATION = 25.0, 35.0
RMS_THRESHOLD, VAR_THRESHOLD = 1e-8, 1e-12
