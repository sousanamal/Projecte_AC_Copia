"""Utilitats compartides pels scripts d'experiments (NO és codi de src/)."""
import json
import sys
from pathlib import Path

B = Path(__file__).resolve().parents[1]
A = B.parent / "BlocA"
if str(A) not in sys.path:
    sys.path.insert(0, str(A))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import normalize

from src.boaw import fit_dictionary, histograms
from src.cleaning import get_valid_files
from src.config import SEED
from src.data import get_data, take, trainval_index
from src.pipeline import DEFAULTS, best_config

RESULTS_DIR = B / "results"
FEATURES = ["mfcc", "mel", "img"]
FEATURE_LABEL = {"mfcc": "MFCC (20)", "mel": "Log-mel (40)", "img": "Imatge · SIFT dens (128)"}
DEFAULT_N_CLUSTERS = list(range(5, 21))


def out_dir(section, feature=None):
    """W3/BlocB/results/<section>/<feature>/"""
    d = RESULTS_DIR / section / (feature or "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def sweep_csv(feature):
    return RESULTS_DIR / "sweep" / feature / f"sweep_{feature}.csv"

def load_sweep(feature):
    p = sweep_csv(feature)
    return pd.read_csv(p) if p.exists() else None


def resolve_config(feature, n_fft=None, overlap=None, k=None):
    """Si no s'indica res, usa la MILLOR configuració de l'escombrat d'aquesta característica."""
    if n_fft is None and overlap is None and k is None:
        b = best_config(feature)
        if b:
            print(f"Configuració = millor de l'escombrat ({feature}): {b}")
            return b, "millor de l'escombrat K-fold"
        print("AVÍS: no hi ha escombrat; s'usen els valors per defecte", DEFAULTS)
    cfg = dict(n_fft=DEFAULTS["n_fft"] if n_fft is None else n_fft,
               overlap=DEFAULTS["overlap"] if overlap is None else overlap,
               k=DEFAULTS["k"] if k is None else k)
    return cfg, "manual / per defecte"


def get_trainval_boaw(feature, cfg):
    """Carrega les 849 pistes (train+validation) sense tocar el Test, ajusta el diccionari
    i retorna (H, y_true, genres). Nota: y_true NO s'usa mai per entrenar."""
    tracks, y, genres, _ = get_data(feature, cfg["n_fft"], cfg["overlap"])
    files, _, _ = get_valid_files()
    tv = trainval_index(files, y)
    tv_tracks = take(tracks, tv)
    y_tv = y[tv]
    dic = fit_dictionary(tv_tracks, cfg["k"], SEED)
    H = histograms(tv_tracks, dic)
    return H, y_tv, genres


def transform_histograms(H, mode="hellinger_pca", n_components=30, seed=SEED):
    """Preprocessament dels histogrames BoAW per evitar la maledicció de la dimensionalitat:
      - 'direct': histograma normalitzat L2
      - 'hellinger': arrel quadrada + normalització L2
      - 'hellinger_pca': arrel quadrada + L2 + PCA (20-50 dims)
    """
    if mode == "direct":
        return normalize(H, norm="l2")
    H_sqrt = normalize(np.sqrt(np.maximum(H, 0.0)), norm="l2")
    if mode == "hellinger":
        return H_sqrt
    if mode == "hellinger_pca":
        n_comp = min(n_components, H_sqrt.shape[0] - 1, H_sqrt.shape[1])
        return PCA(n_components=n_comp, random_state=seed).fit_transform(H_sqrt)
    raise ValueError(f"Mode desconegut: {mode}")


def cluster_purity(y_true, y_pred):
    """Percentatge de pistes que pertanyen al gènere majoritari dins de cada clúster."""
    df = pd.DataFrame({"true": y_true, "pred": y_pred})
    majority_sum = df.groupby("pred")["true"].apply(lambda s: s.value_counts().iloc[0]).sum()
    return float(majority_sum / len(y_true))


def evaluate_clustering(X, y_true, labels):
    """Calcula mètriques internes (Silhouette) i externes (ARI, NMI, Puresa)."""
    n_unique = len(set(labels))
    sil = float(silhouette_score(X, labels)) if 1 < n_unique < len(X) else float("nan")
    ari = float(adjusted_rand_score(y_true, labels))
    nmi = float(normalized_mutual_info_score(y_true, labels))
    pur = cluster_purity(y_true, labels)
    return dict(silhouette=sil, ari=ari, nmi=nmi, purity=pur)


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))