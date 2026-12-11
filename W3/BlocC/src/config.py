"""Rutes i constants compartides per tot el Bloc C (W3). Mateix estil que W3/BlocA/src/config.py.

Bloc C = mateix pipeline que el Bloc A però sobre el subconjunt FMA (hiphop, pop, rock) i amb una
partició AGRUPADA PER ARTISTA: cap artista apareix en dos conjunts (train/val/test)."""
from pathlib import Path

C_DIR = Path(__file__).resolve().parents[1]               # W3/BlocC
REPO_ROOT = C_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data" / "fma_subset"              # àudio MP3 (descarregar_dades/download_fma_subset.py)
CACHE_DIR = C_DIR / "cache"                               # no es puja a GitHub
RESULTS_DIR = C_DIR / "results"                           # CSV i gràfiques (sí que es pugen)

# Metadades (track_id, genre, artist, path...). El script de descàrrega la deixa dins de DATA_DIR;
# una còpia és també a l'arrel del repositori. Es fa servir la primera que existeixi.
METADATA_CANDIDATES = [DATA_DIR / "fma_subset_metadata.csv", REPO_ROOT / "fma_subset_metadata.csv"]

SR = 22050
SEED = 42

# Partició per artista (FRACCIONS DEL TOTAL de pistes, com al Bloc A: 70 / 15 / 15).
#   Al Bloc A: test = 15% del total i validation = 15% del total (VAL_SIZE/(1-TEST_SIZE) sobre el 85% restant).
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15
SPLIT_NAMES = ("train", "val", "test")
SPLIT_FRACTIONS = (TRAIN_SIZE, VAL_SIZE, TEST_SIZE)
SPLIT_RESTARTS = 300      # reinicis aleatoris de la cerca de la partició (se'n queda la millor)
N_FOLDS = 5               # K-fold sobre train+validation, també agrupat per artista

# Escombrat en DUES ETAPES (01_sweep.py), igual que al Bloc A: etapa 1 amb k FIXA per triar la finestra;
# etapa 2 amb les TOP_N millors finestres per triar k. Justificació de k=1000: results/sweep/justificacio_k_fixa.md
# (aquí, amb les dades de FMA) i W3/BlocA/results/sweep/justificacio_k_fixa.md (GTZAN). Mateix valor que al Bloc A.
K_FIX = 1000
TOP_N = 5

# Neteja. A diferència de GTZAN (WAV, mono, 22050 Hz), FMA són MP3 estèreo a 44.1/48 kHz...: la freqüència
# de mostreig i els canals NO es descarten (librosa remostreja a SR i fa mono). Només es descarta el que és
# realment inservible (il·legible, curt/llarg, silenci, constant, NaN).
MIN_DURATION, MAX_DURATION = 25.0, 35.0
RMS_THRESHOLD, VAR_THRESHOLD = 1e-8, 1e-12
