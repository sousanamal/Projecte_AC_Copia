"""Gràfiques separades i anàlisi automàtica de l'escombrat (les usa 01_sweep.py).
Igual que a W2, però cada punt és ara la MITJANA DE K FOLDS i la barra d'error és la desviació entre folds."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import FEATURE_LABEL, out_dir

ALGO_LABEL = {"kmeans": "K-Means", "ward": "Aglomeratiu (Ward)", "gmm": "GMM"}
COL = {"kmeans": "tab:blue", "ward": "tab:orange", "gmm": "tab:green"}


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def plot_metrics_vs_clusters(df, feature, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    metrics = [
        ("silhouette", "Silhouette Score (interna, sense etiquetes)"),
        ("ari", "ARI - Adjusted Rand Index (vs gèneres)"),
        ("nmi", "NMI - Normalized Mutual Info (vs gèneres)"),
        ("purity", "Puresa dels clústers (vs gèneres)"),
    ]
    for ax, (col, title) in zip(axes.flat, metrics):
        for algo, grp in df.groupby("algorithm"):
            grp = grp.sort_values("n_clusters")
            ax.plot(grp.n_clusters, grp[col], marker="o", lw=2,
                    color=COL.get(algo), label=ALGO_LABEL.get(algo, algo))
        ax.axvline(10, color="gray", ls=":", label="10 gèneres reals" if col == "silhouette" else None)
        ax.set(title=title, ylabel=col.upper())
        ax.grid(alpha=0.3)
    axes[1][0].set_xlabel("Nombre de grups (clústers)")
    axes[1][1].set_xlabel("Nombre de grups (clústers)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{FEATURE_LABEL[feature]} · Evolució del clustering (5 a 20 grups)")
    _save(fig, out, "01_metriques_per_grups.png")


def plot_top_configs(df, feature, out):
    t = df.sort_values("nmi", ascending=False).head(10).iloc[::-1]
    labels = [f"{ALGO_LABEL.get(r.algorithm, r.algorithm)} · G={int(r.n_clusters)}" for r in t.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(labels, t.nmi, color="tab:blue", label="NMI")
    ax.barh(labels, t.ari, color="tab:orange", alpha=0.7, label="ARI")
    ax.set(xlabel="Puntuació", title=f"{FEATURE_LABEL[feature]} · Top 10 configuracions (ordenat per NMI)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, out, "02_top10_grups.png")


def write_analysis(df, feature, out):
    best_sil = df.loc[df.silhouette.idxmax()]
    best_nmi = df.loc[df.nmi.idxmax()]
    L = [
        f"# Anàlisi automàtica del clustering · {FEATURE_LABEL[feature]}",
        "",
        "_Xifres calculades sobre train+validation (849 pistes) sense usar etiquetes per entrenar._",
        "",
        "## Punts òptims trobats",
        f"- **Màxim Silhouette (mètrica interna):** {ALGO_LABEL[best_sil.algorithm]} amb **{int(best_sil.n_clusters)} grups** "
        f"(Silhouette={best_sil.silhouette:.3f}, ARI={best_sil.ari:.3f}, NMI={best_sil.nmi:.3f}, Puresa={best_sil.purity:.3f})",
        f"- **Màxim NMI (coincidència amb gèneres reals):** {ALGO_LABEL[best_nmi.algorithm]} amb **{int(best_nmi.n_clusters)} grups** "
        f"(NMI={best_nmi.nmi:.3f}, ARI={best_nmi.ari:.3f}, Puresa={best_nmi.purity:.3f}, Silhouette={best_nmi.silhouette:.3f})",
        "",
        "## Resultats per algorisme a G=10 (nombre real de gèneres)",
        "",
        "| Algorisme | Silhouette | ARI | NMI | Puresa |",
        "|---|---|---|---|---|",
    ]
    g10 = df[df.n_clusters == 10]
    for r in g10.itertuples():
        L.append(f"| {ALGO_LABEL[r.algorithm]} | {r.silhouette:.3f} | {r.ari:.3f} | {r.nmi:.3f} | {r.purity:.3f} |")
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def make_all(df, feature):
    out = out_dir("sweep", feature)
    df.sort_values(["nmi", "silhouette"], ascending=False).round(4).to_csv(out / "ranking.csv", index=False)
    plot_metrics_vs_clusters(df, feature, out)
    plot_top_configs(df, feature, out)
    write_analysis(df, feature, out)
    print(f"\nTop 5 ({feature}):")
    print(df.sort_values("nmi", ascending=False).head(5).round(3).to_string(index=False))
    print(f"Resultats a {out}")