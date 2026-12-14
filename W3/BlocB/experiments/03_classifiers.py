"""D9 — Comparació directa d'algorismes de clustering (K-Means, Ward, GMM) i projecció 2D.

Ús:
    python W3/BlocB/experiments/03_classifiers.py --feature mfcc
"""
import argparse

import _common
from _common import (
    evaluate_clustering,
    get_trainval_boaw,
    out_dir,
    resolve_config,
    save_json,
    transform_histograms,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans,SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.mixture import GaussianMixture

from src.config import SEED

ALGO_NAMES = {"kmeans": "K-Means", "ward": "Aglomeratiu (Ward)", "gmm": "GMM", "spectral": "Espectral"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=["mfcc", "mel", "img"])
    p.add_argument("--n_clusters", type=int, default=10)
    p.add_argument("--pca_dim", type=int, default=30)
    a = p.parse_args()

    cfg, how = resolve_config(a.feature)
    out = out_dir("classifiers", a.feature)

    H, y_true, genres = get_trainval_boaw(a.feature, cfg)
    X = transform_histograms(H, mode="hellinger_pca", n_components=a.pca_dim, seed=SEED)

    models = {
        "kmeans": KMeans(n_clusters=a.n_clusters, random_state=SEED, n_init=10).fit_predict(X),
        "ward": AgglomerativeClustering(n_clusters=a.n_clusters, linkage="ward").fit_predict(X),
        "gmm": GaussianMixture(n_components=a.n_clusters, covariance_type="diag", random_state=SEED, n_init=5).fit_predict(X),
        "spectral": SpectralClustering(n_clusters=a.n_clusters, affinity="nearest_neighbors", n_neighbors=15, assign_labels="kmeans", random_state=SEED).fit_predict(X),
    }

    rows = []
    for key, labels in models.items():
        m = evaluate_clustering(X, y_true, labels)
        rows.append(dict(algorithm=key, nom=ALGO_NAMES[key], n_clusters=a.n_clusters, **m))
        # Desem la taula grup x gènere de cada algorisme
        ct = pd.crosstab(pd.Series(labels, name="Grup"), pd.Series([genres[i] for i in y_true], name="Gènere"))
        ct.to_csv(out / f"taula_{key}.csv")

    df = pd.DataFrame(rows).sort_values("nmi", ascending=False)
    df.round(4).to_csv(out / "metriques.csv", index=False)
    save_json(out / "config.json", dict(feature=a.feature, boaw_cfg=cfg, n_clusters=a.n_clusters, pca_dim=a.pca_dim))

    # 1. Gràfica comparativa dels 3 algorismes
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(df))
    w = 0.2
    for i, (col, lbl) in enumerate([("silhouette", "Silhouette"), ("ari", "ARI"), ("nmi", "NMI"), ("purity", "Puresa")]):
        ax.bar(x + (i - 1.5) * w, df[col], w, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(df.nom)
    ax.set(ylim=(0, 1), ylabel="Puntuació", title=f"Comparació d'algorismes no supervisats (G={a.n_clusters}, {a.feature})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "comparacio.png", dpi=150)
    plt.close(fig)

    # 2. Projecció 2D (t-SNE): Gènere real vs Millor clustering
    best_algo = df.iloc[0].algorithm
    best_labels = models[best_algo]
    X_tsne = TSNE(n_components=2, random_state=SEED, init="pca", learning_rate="auto").fit_transform(X)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    cmap = plt.get_cmap("tab10")
    for idx_g, g_name in enumerate(genres):
        m = y_true == idx_g
        axes[0].scatter(X_tsne[m, 0], X_tsne[m, 1], s=18, alpha=0.75, color=cmap(idx_g), label=g_name)
    axes[0].set_title("Projecció t-SNE · Etiquetes reals (gèneres)")
    axes[0].legend(fontsize=7, ncol=2)

    for c_id in range(a.n_clusters):
        m = best_labels == c_id
        axes[1].scatter(X_tsne[m, 0], X_tsne[m, 1], s=18, alpha=0.75, color=cmap(c_id % 10), label=f"Grup {c_id}")
    axes[1].set_title(f"Projecció t-SNE · Grups descoberts ({ALGO_NAMES[best_algo]})")
    axes[1].legend(fontsize=7, ncol=2)

    for ax in axes:
        ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "projeccio_2d_tsne.png", dpi=150)
    plt.close(fig)

    print(df.round(3).to_string(index=False))
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()