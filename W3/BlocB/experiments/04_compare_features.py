"""D9 — Comparació de representacions d'histograma BoAW per al clustering:
  1. Histograma directe (L2)
  2. Arrel quadrada (normalització Hellinger)
  3. Arrel quadrada + PCA (30 dimensions)

Ús:
    python W3/BlocB/experiments/04_compare_features.py
"""
import _common
from _common import (
    FEATURES,
    FEATURE_LABEL,
    evaluate_clustering,
    get_trainval_boaw,
    out_dir,
    resolve_config,
    transform_histograms,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans

from src.config import SEED

MODES = {
    "direct": "Histograma directe (L2)",
    "hellinger": "Arrel quadrada (Hellinger)",
    "hellinger_pca": "Hellinger + PCA (30D)",
}


def main():
    out = out_dir("comparison")
    rows = []

    for feat in FEATURES:
        cfg, _ = resolve_config(feat)
        H, y_true, _ = get_trainval_boaw(feat, cfg)

        for mode_key, mode_label in MODES.items():
            X = transform_histograms(H, mode=mode_key, n_components=30, seed=SEED)
            for algo, labels in [
                ("K-Means", KMeans(n_clusters=10, random_state=SEED, n_init=10).fit_predict(X)),
                ("Ward", AgglomerativeClustering(n_clusters=10, linkage="ward").fit_predict(X)),
            ]:
                m = evaluate_clustering(X, y_true, labels)
                rows.append(dict(
                    feature=feat,
                    feature_label=FEATURE_LABEL[feat],
                    mode=mode_key,
                    mode_label=mode_label,
                    algorithm=algo,
                    **m,
                ))

    df = pd.DataFrame(rows)
    df.round(4).to_csv(out / "comparacio_preprocessament.csv", index=False)

    # Gràfica comparativa (NMI i ARI per preprocessament)
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(5.5 * len(FEATURES), 4.8), sharey=True)
    for ax, feat in zip(axes, FEATURES):
        sub = df[(df.feature == feat) & (df.algorithm == "K-Means")].set_index("mode").loc[list(MODES)]
        x = np.arange(len(MODES))
        w = 0.25
        ax.bar(x - w, sub.nmi, w, label="NMI")
        ax.bar(x, sub.ari, w, label="ARI")
        ax.bar(x + w, sub.purity, w, label="Puresa")
        ax.set_xticks(x)
        ax.set_xticklabels([MODES[k] for k in MODES], rotation=15, ha="right", fontsize=8)
        ax.set(title=f"{FEATURE_LABEL[feat]} · K-Means (G=10)", ylim=(0, 1), ylabel="Puntuació")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "01_comparacio_preprocessament.png", dpi=150)
    plt.close(fig)

    # Anàlisi automàtica
    L = [
        "# Comparació de preprocessament d'histogrames per al clustering (G=10)",
        "",
        "| Característica | Preprocessament | Algorisme | Silhouette | ARI | NMI | Puresa |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in df.sort_values("nmi", ascending=False).itertuples():
        L.append(f"| {r.feature_label} | {r.mode_label} | {r.algorithm} | {r.silhouette:.3f} | {r.ari:.3f} | {r.nmi:.3f} | {r.purity:.3f} |")
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print("\n=== COMPARACIÓ PREPROCESSAMENT (G=10) ===")
    print(df.sort_values("nmi", ascending=False).round(3).to_string(index=False))
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()