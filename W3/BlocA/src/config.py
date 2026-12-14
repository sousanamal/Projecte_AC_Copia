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

# Imatges d'espectrograma -> descriptors SIFT. UN SOL INTERRUPTOR escull com es trien els punts:
#   "dens"    : punts FIXOS en una graella regular (SIFT_STEP, SIFT_SIZE)
#   "detectat": SIFT detecta ell mateix els punts d'interès (SIFT_NFEATURES, SIFT_CONTRAST, SIFT_EDGE, SIFT_SIGMA)
SIFT_MODE = "dens"
# --- només per a "dens" ---
SIFT_STEP = 12            # distància (px) entre punts de la graella
SIFT_SIZE = 16            # mida (px) de la zona que descriu cada descriptor
# --- només per a "detectat" ---
SIFT_NFEATURES = 0        # màxim de punts per imatge (0 = sense límit)
SIFT_CONTRAST = 0.04      # llindar de contrast: MÉS PETIT = més punts (valor per defecte d'OpenCV: 0.04)
SIFT_EDGE = 10            # llindar de vores: MÉS GRAN = es descarten menys punts de vora
SIFT_SIGMA = 1.6          # desenfocament inicial (per defecte d'OpenCV: 1.6)
IMAGE_CROP = (0, 0, 0, 0) # (esquerra, dalt, dreta, baix) en px a retallar si la imatge té marges/eixos
# Els valors SIFT_STEP/SIFT_SIZE d'aquí són els de PARTIDA: l'escombrat (01_sweep.py, etapa 1 de «img») prova una
# graella de (step, size) i la millor combinació es fa servir automàticament a la resta d'experiments.

# Escombrat en DUES ETAPES (01_sweep.py). Etapa 1: k FIXA i es busca la millor finestra (àudio) o els millors
# paràmetres del SIFT dens (imatge). Etapa 2: amb les TOP_N millors configuracions de l'etapa 1 es busca k.
# Per què k=1000: vegeu experiments/justifica_k_fixa.py i results/sweep/justificacio_k_fixa.md. Resum (graella
# completa anterior, GTZAN i FMA): és la k més petita amb la qual la millor finestra real queda sempre dins del top 5
# i la pèrdua mitjana respecte a la millor k de cada finestra és ≈ 0.5 punts. k=500 és la meitat de cara però a MFCC
# de GTZAN deixava la millor finestra en ÚLTIMA posició; k ≤ 200 perd 2-5 punts; k=2000 costa el doble sense guany clar.
K_FIX = 1000
TOP_N = 5                 # configuracions de l'etapa 1 que passen a l'etapa 2

# Neteja (idèntica a W1/W2)
EXPECTED_CHANNELS = 1
MIN_DURATION, MAX_DURATION = 25.0, 35.0
RMS_THRESHOLD, VAR_THRESHOLD = 1e-8, 1e-12
