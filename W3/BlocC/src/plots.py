"""Funcions de visualització unificades per a tot el Bloc C (escombrat, splits i classificadors)."""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from .config import FEATURE_LABEL, GENRES, out_dir
from .data import n_val

CHANCE_3CLASS = 1.0 / len(GENRES)
SPLIT_LABELS = {"random": "Random Split", "artist": "Artist Split"}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_confusion(y_true, y_pred, genres, path, title=""):
    labels = list(range(len(genres)))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=genres).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format=".2f"
    )
    ax.set_title(title)
    _save(fig, path)


def plot_split_composition(res, genres, path):
    """Gràfica de composició de gèneres per conjunt (train/val/test)."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    bottom = np.zeros(len(res))
    for g in genres:
        v = res[g].values
        ax.bar(res.conjunt, v, bottom=bottom, label=g)
        bottom += v
    for i, t in enumerate(bottom):
        ax.text(i, t + 2, f"{int(t)} ({res.percent_pistes[i]:.1%} · {res.artistes[i]} art.)", ha="center", fontsize=8)
    ax.set(ylabel="Pistes", title="Composició de cada conjunt (dataset reduït 300 pistes)", ylim=(0, bottom.max() * 1.15))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def plot_artist_track_distribution(tab, split_names, path):
    """Histograma de pistes per artista i conjunt."""
    colors = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green"}
    size = tab.groupby(["artist", "split"]).size().reset_index(name="n")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    max_n = max(2, int(size.n.max()))
    bins = np.arange(1, max_n + 2) - 0.5
    ax.hist(
        [size[size.split == s].n for s in split_names],
        bins=bins,
        stacked=True,
        color=[colors[s] for s in split_names],
        label=list(split_names),
    )
    ax.set(xlabel="Pistes de l'artista", ylabel="# Artistes", title="Pistes per artista i conjunt (dataset reduït)")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_comparacio_splits(metrics, out_path):
    """Gràfica 1 final del Bloc C: accuracy train/validation/test de Random Split vs Artist Split."""
    order = ["train", "val", "test"]
    pretty = ["Train", "Validation", "Test"]
    x = np.arange(len(order))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, strategy in enumerate(("random", "artist")):
        q = metrics[metrics.strategy == strategy].set_index("subset").reindex(order)
        bars = ax.bar(x + (j - 0.5) * width, q.accuracy, width, label=SPLIT_LABELS[strategy])
        for bar, value in zip(bars, q.accuracy):
            if pd.notna(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.015,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
    ax.set_xticks(x, pretty)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Millor configuració: Random Split vs Artist Split (300 pistes)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save(fig, out_path)


def plot_matrius_comparacio(preds_dict, out_path):
    """Gràfica 2 final del Bloc C: dues matrius de confusió normalitzades amb escala comuna."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, strategy in zip(axes, ("random", "artist")):
        pred = preds_dict[strategy]
        cm = confusion_matrix(pred.genre_true, pred.genre_pred, labels=GENRES, normalize="true")
        display = ConfusionMatrixDisplay(cm, display_labels=GENRES)
        display.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
        display.im_.set_clim(0, 1)
        ax.set_title(SPLIT_LABELS[strategy])
        ax.set_xlabel("Gènere predit")
        ax.set_ylabel("Gènere real")
    fig.suptitle("Matrius de confusió — millors configuracions (test)")
    _save(fig, out_path)


def aggregate_sweep(df):
    g = (
        df.groupby(["n_fft", "overlap", "k"])
        .agg(acc=("val_acc", "mean"), acc_std=("val_acc", "std"), f1=("val_f1", "mean"), n=("val_acc", "size"))
        .reset_index()
    )
    g["acc_std"] = g.acc_std.fillna(0.0)
    return g


def _sel(g, n_fft=None, overlap=None, k=None):
    d = g
    if n_fft is not None:
        d = d[d.n_fft == n_fft]
    if overlap is not None:
        d = d[np.isclose(d.overlap, overlap)]
    if k is not None:
        d = d[d.k == k]
    return d


def _refs(g):
    ffts, ovs = sorted(g.n_fft.unique()), sorted(g.overlap.unique())
    f0 = 512 if 512 in ffts else ffts[len(ffts) // 2]
    o0 = 0.5 if any(np.isclose(ovs, 0.5)) else ovs[len(ovs) // 2]
    return int(f0), float(o0)


def _logk(ax, ks):
    ax.set_xscale("log")
    ax.set_xticks(sorted(ks))
    ax.set_xticklabels([str(int(k)) for k in sorted(ks)])
    ax.minorticks_off()


def make_sweep_report(df, feature):
    """Genera les gràfiques i l'informe markdown automàtic de l'escombrat."""
    out = out_dir("sweep", feature)
    g = aggregate_sweep(df)
    g.sort_values("acc", ascending=False).round(4).to_csv(out / "ranking.csv", index=False)
    best = g.loc[g.acc.idxmax()]
    f0, o0 = _refs(g)

    d = _sel(g, f0, o0).sort_values("k")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(d.k, d.acc, yerr=d.acc_std, marker="o", capsize=3, lw=2, label="Accuracy (K-fold)")
    ax.plot(d.k, d.f1, marker="s", ls="--", alpha=0.7, label="Macro F1")
    ax.axhline(CHANCE_3CLASS, color="gray", ls=":", label=f"Atzar ({CHANCE_3CLASS:.0%})")
    b = d.loc[d.acc.idxmax()]
    ax.annotate(
        f"millor: k={int(b.k)}\nacc={b.acc:.3f}",
        (b.k, b.acc),
        textcoords="offset points",
        xytext=(15, -40),
        arrowprops=dict(arrowstyle="->"),
    )
    _logk(ax, d.k)
    ax.set(
        xlabel="k (mida del vocabulari)",
        ylabel="Accuracy (mitjana ± std)",
        ylim=(0, 1.05),
        title=f"{FEATURE_LABEL[feature]} · efecte de k (n_fft={f0}, ov={o0:.0%})",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, out / "01_k.png")

    t = g.sort_values("acc", ascending=False).head(10).iloc[::-1]
    labels = [f"k={int(r.k)} · fft={int(r.n_fft)} · ov={r.overlap:.0%}" for r in t.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, t.acc, xerr=t.acc_std, color="tab:blue", capsize=3)
    ax.set(xlabel="Accuracy (K-fold)", title=f"{FEATURE_LABEL[feature]} · 10 millors configuracions")
    ax.set_xlim(max(0, t.acc.min() - 0.08), 1.05)
    ax.grid(axis="x", alpha=0.3)
    _save(fig, out / "02_top10_configuracions.png")

    nv = n_val()
    se = math.sqrt(best.acc * (1 - best.acc) / nv) if nv else 0.01
    L = [
        f"# Anàlisi automàtica de l'escombrat · {FEATURE_LABEL[feature]} (dataset reduït)",
        "",
        f"- Configuracions: {len(g)} · folds: {df.fold.nunique()} · pistes avaluades: {nv}",
        f"- **Millor configuració:** k={int(best.k)}, n_fft={int(best.n_fft)}, solapament={best.overlap:.0%} "
        f"→ accuracy {best.acc:.3f} ± {best.acc_std:.3f}, macro F1 {best.f1:.3f}",
        f"- **Soroll binomial estimat:** ±{2*se*100:.1f} punts (IC 95%).",
    ]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Top 5 ({feature}):\n{g.sort_values('acc', ascending=False).head(5).round(3).to_string(index=False)}")
