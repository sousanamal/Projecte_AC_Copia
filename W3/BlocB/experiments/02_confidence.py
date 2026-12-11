"""D9 — Anàlisi d'incertesa de grups (GMM soft clustering) i matriu grup × gènere.

Ús:
    python W3/BlocB/experiments/02_confidence.py --feature mfcc
    python W3/BlocB/experiments/02_confidence.py --feature mfcc --n_clusters 10
"""
import argparse

import _common
from _common import (
    get_trainval_boaw,
    load_sweep,
    out_dir,
    resolve_config,
    save_json,
    transform_histograms,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from src.config import SEED


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=["mfcc", "mel", "img"])
    p.add_argument("--n_clusters", type=int, default=None, help="per defecte: millor G de GMM al sweep (o 10)")
    p.add_argument("--pca_dim", type=int, default=30)
    a = p.parse_args()

    cfg, how = resolve_config(a.feature)
    out = out_dir("confidence", a.feature)

    n_c = a.n_clusters
    if n_c is None:
        sw = load_sweep(a.feature)
        if sw is not None and "gmm" in sw.algorithm.values:
            gmm_sw = sw[sw.algorithm == "gmm"]
            n_c = int(gmm_sw.loc[gmm_sw.nmi.idxmax(), "n_clusters"])
        else:
            n_c = 10

    H, y_true, genres = get_trainval_boaw(a.feature, cfg)
    X = transform_histograms(H, mode="hellinger_pca", n_components=a.pca_dim, seed=SEED)

    gmm = GaussianMixture(n_components=n_c, covariance_type="full", random_state=SEED, n_init=5).fit(X)
    proba = gmm.predict_proba(X)
    groups = proba.argmax(axis=1)
    max_prob = proba.max(axis=1)
    entropy = -np.sum(proba * np.log(np.clip(proba, 1e-12, 1.0)), axis=1) / np.log(n_c)

    # Taula grup x gènere
    ct = pd.crosstab(
        pd.Series(groups, name="Grup"),
        pd.Series([genres[i] for i in y_true], name="Gènere"),
    )
    ct.to_csv(out / "taula_grup_genere.csv")
    ct_norm = ct.div(ct.sum(axis=1), axis=0)

    # Resum per grup (gènere dominant i puresa)
    grp_rows = []
    for g_id in ct.index:
        row = ct.loc[g_id]
        dom_genre = row.idxmax()
        purity = row.max() / row.sum()
        grp_rows.append(dict(
            grup=int(g_id),
            mida=int(row.sum()),
            genere_dominant=dom_genre,
            puresa=round(float(purity), 4),
            prob_mitjana_assignacio=round(float(max_prob[groups == g_id].mean()), 4),
        ))
    pd.DataFrame(grp_rows).to_csv(out / "resum_grups.csv", index=False)

    save_json(out / "config.json", dict(
        feature=a.feature, boaw_cfg=cfg, n_clusters=n_c, pca_dim=a.pca_dim,
        prob_max_mitjana=round(float(max_prob.mean()), 4),
        entropia_normalitzada_mitjana=round(float(entropy.mean()), 4),
    ))

    # 1. Heatmap grup x gènere (el gràfic clau demanat a la Guia W3)
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.45 * n_c + 2)))
    im = ax.imshow(ct_norm.values, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(ct.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels([f"Grup {g} (n={ct.loc[g].sum()})" for g in ct.index])
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            cnt = ct.values[i, j]
            if cnt > 0:
                pct = ct_norm.values[i, j]
                ax.text(j, i, f"{cnt}\n({pct:.0%})", ha="center", va="center",
                        fontsize=7, color="w" if pct > 0.5 else "k")
    ax.set(xlabel="Gènere real (només avaluació)", ylabel="Clúster GMM",
           title=f"Distribució Grup × Gènere · GMM (G={n_c}, {a.feature})")
    fig.colorbar(im, label="Proporció dins del grup")
    fig.tight_layout()
    fig.savefig(out / "01_heatmap_grup_genere.png", dpi=150)
    plt.close(fig)

    # 2. Histograma de certesa d'assignació GMM
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.hist(max_prob, bins=20, color="tab:purple", edgecolor="white")
    ax.axvline(max_prob.mean(), color="k", ls="--", label=f"Mitjana = {max_prob.mean():.2f}")
    ax.set(xlabel="Probabilitat màxima de pertinença al clúster (GMM)", ylabel="# pistes",
           title=f"Certesa d'assignació als clústers · GMM (G={n_c}, {a.feature})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "02_certesa_gmm.png", dpi=150)
    plt.close(fig)

    print(f"\n=== TAULA GRUP × GÈNERE (GMM, G={n_c}, {a.feature}) ===")
    print(ct.to_string())
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()