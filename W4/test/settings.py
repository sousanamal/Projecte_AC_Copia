"""Rutes i constants de l'avaluació final (W4/test).

La configuració final és DEFINITIVA: no s'optimitza res aquí. Cada valor ve de les setmanes anteriors
(vegeu W4/Classificador final/experiment.py) i run_test.py comprova que el que s'executa hi coincideix.
"""
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent                     # W4/test
REPO_ROOT = TEST_DIR.parents[1]
BLOC_A = REPO_ROOT / "W3" / "BlocA"                            # pipeline reutilitzat (src/)
CLASSIFICADOR_FINAL = REPO_ROOT / "W4" / "Classificador final" / "experiment.py"
CV_SEARCH_CSV = REPO_ROOT / "W4" / "Classificador final" / "results" / "cerca_hiperparametres.csv"
W2_SPLIT = REPO_ROOT / "W2" / "results" / "split.json"         # defineix el test (noms de fitxer)
FEATURES_CSV = REPO_ROOT / "data" / "features_30_sec.csv"      # NOMÉS per a l'anàlisi posterior

RESULTS = TEST_DIR / "results"
METRICS = RESULTS / "metrics"
PREDICTIONS = RESULTS / "predictions"
FIGURES = RESULTS / "figures"
ARTIFACTS = TEST_DIR / "artifacts"                             # vocabulari + SVM entrenats NOMÉS amb train

# ---- Configuració definitiva (enunciat W4) ----
FINAL = dict(feature="mfcc", n_fft=1024, overlap=0.25, k=1000)
SVM = dict(C=100, gamma_f=0.03)        # gamma real de SVC = gamma_f / k = 3e-5 (igual que a l'escombrat de W4)
SEED = 42

# ---- Estadística ----
N_BOOTSTRAP = 10_000
ALPHA = 0.05                            # IC del 95%

# ---- Anàlisi d'errors ----
MIN_CONFUSION_CASES = 3                 # confusions «rellevants»: >= 3 pistes de test (real -> predit)
N_TOP_FEATURES = 6                      # característiques acústiques mostrades per parella
N_TOP_PAIRS_PLOT = 3                    # parelles amb figura pròpia
NON_FEATURE_COLUMNS = ("filename", "length", "label")

# Característiques prioritàries de l'enunciat (per al CSV d'errors i el resum)
PRIORITY_FEATURES = [
    "rms_mean", "rms_var", "tempo",
    "spectral_centroid_mean", "spectral_bandwidth_mean", "rolloff_mean",
    "zero_crossing_rate_mean", "zero_crossing_rate_var",
    "chroma_stft_mean", "harmony_mean", "perceptr_mean",
    "mfcc1_mean", "mfcc2_mean", "mfcc3_mean", "mfcc4_mean",
]


def ensure_dirs():
    for d in (METRICS, PREDICTIONS, FIGURES, ARTIFACTS):
        d.mkdir(parents=True, exist_ok=True)
