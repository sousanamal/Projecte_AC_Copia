"""D9 — Escombrat no supervisat de nombre de grups (5 a 20) amb K-Means, Ward i GMM.

Ús:
    python W3/BlocB/experiments/01_sweep.py --feature mfcc
    python W3/BlocB/experiments/01_sweep.py --feature mel
    python W3/BlocB/experiments/01_sweep.py --feature mfcc --plots-only
"""
import argparse
import sys

import _common
from _common import (
    DEFAULT_N_CLUSTERS,
    evaluate_clustering,
    get_trainval_boaw,
    load_sweep,
    resolve_config,
    save_json,
    sweep_csv,
    transform_histograms,
)

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture

import sweep_plots
from src.config import SEED


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=["mfcc", "mel", "img"])
    p.add_argument("--n_fft", type=int, default=None)
    p.add_argument("--overlap", type=float, default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--n_clusters", type=int, nargs="+", default=DEFAULT_N_CLUSTERS)
    p.add_argument("--pca_dim", type=int, default=30)
    p.add_argument("--plots-only", action="store_true")
    return p.parse_args()


def fit_predict_algo(algo, n_c, X):
    if algo == "kmeans":
        return KMeans(n_clusters=n_c, random_state=SEED, n_init=10).fit_predict(X)
    if algo == "ward":
        return AgglomerativeClustering(n_clusters=n_c, linkage="ward").fit_predict(X)
    if algo == "gmm":
        return GaussianMixture(n_components=n_c, covariance_type="diag", random_state=SEED, n_init=3).fit_predict(X)
    if algo == "spectral":
        return SpectralClustering(
            n_clusters=n_c,
            affinity="nearest_neighbors",
            n_neighbors=15,
            assign_labels="kmeans",
            random_state=SEED,
        ).fit_predict(X)
    raise ValueError(algo)


def run(a):
    csv = sweep_csv(a.feature)
    csv.parent.mkdir(parents=True, exist_ok=True)
    cfg, how = resolve_config(a.feature, a.n_fft, a.overlap, a.k)
    H, y_true, _ = get_trainval_boaw(a.feature, cfg)
    X = transform_histograms(H, mode="hellinger_pca", n_components=a.pca_dim, seed=SEED)

    save_json(csv.parent / "config.json", dict(feature=a.feature, boaw_cfg=cfg, origen=how,
                                               preprocessament=f"Hellinger (arrel quadrada + L2) + PCA({a.pca_dim})",
                                               dades="849 pistes (train+validation); etiquetes NO usades per entrenar"))

    rows = []
    for n_c in a.n_clusters:
        for algo in ["kmeans", "ward", "gmm", "spectral"]:
            labels = fit_predict_algo(algo, n_c, X)
            metrics = evaluate_clustering(X, y_true, labels)
            rows.append(dict(feature=a.feature, algorithm=algo, n_clusters=n_c, **metrics))
            print(f"{a.feature} {algo:7s} G={n_c:2d} -> Sil={metrics['silhouette']:.3f} | ARI={metrics['ari']:.3f} | NMI={metrics['nmi']:.3f} | Pur={metrics['purity']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(csv, index=False)
    return df


if __name__ == "__main__":
    a = parse()
    if a.plots_only:
        df = load_sweep(a.feature)
        if df is None:
            sys.exit(f"No hi ha cap sweep_{a.feature}.csv. Executa l'script sense --plots-only.")
    else:
        df = run(a)
    sweep_plots.make_all(df, a.feature)
