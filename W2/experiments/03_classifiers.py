"""D6 — Comparar classificadors sobre els MATEIXOS histogrames BoAW (validation).

Dades i preprocessament (idèntics per a tots els models):
  1. Característiques per frame (MFCC / log-mel / columnes de la imatge) de cada pista.
  2. StandardScaler + K-Means (k clústers) ajustats NOMÉS amb frames de TRAIN.
  3. Cada pista -> histograma normalitzat de k paraules (vector de k números).
  4. Els classificadors s'entrenen amb els histogrames de TRAIN i s'avaluen amb els de VALIDATION.
Preprocessament propi de cada classificador:
  Random Forest, Gaussian NB: cap (histogrames directes) · kNN, Regressió logística, SVM: StandardScaler
  sobre els histogrames (ajustat només amb train, dins d'un Pipeline).
L'SVM és l'únic que s'ajusta (graella C × gamma triada a validation); la resta usen hiperparàmetres fixos.

Ús:
    python W2/experiments/03_classifiers.py --feature mfcc     # usa la millor configuració del sweep
    python W2/experiments/03_classifiers.py --feature img

Sortida a W2/results/classifiers/<feature>/:
  metriques.csv, metriques_per_classe.csv, svm_graella.csv, config.json,
  comparacio.png, svm_graella.png, matriu_<model>.png i matriu_<model>.csv per a cada model
"""
import argparse
import itertools
import time

import _common
from _common import out_dir, resolve_config, save_json, n_val

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.boaw import fit_dictionary, histograms
from src.config import SEED
from src.data import get_data, take
from src.evaluation import plot_confusion

CS, GAMMAS = [0.1, 1, 10, 100], ["scale", 0.01, 0.1, 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=["mfcc", "mel", "img"])
    p.add_argument("--n_fft", type=int, default=None)
    p.add_argument("--overlap", type=float, default=None)
    p.add_argument("--k", type=int, default=None)
    a = p.parse_args()
    cfg, how = resolve_config(a.feature, a.n_fft, a.overlap, a.k)
    out = out_dir("classifiers", a.feature)

    tracks, y, genres, idx = get_data(a.feature, cfg["n_fft"], cfg["overlap"])
    tr_t, va_t = take(tracks, idx["train"]), take(tracks, idx["val"])
    ytr, yva = y[idx["train"]], y[idx["val"]]
    scaler, km = fit_dictionary(tr_t, cfg["k"], SEED)
    Htr, Hva = histograms(tr_t, scaler, km), histograms(va_t, scaler, km)

    # --- graella de l'SVM (es tria a validation) ---
    grid = []
    for C, g in itertools.product(CS, GAMMAS):
        m = make_pipeline(StandardScaler(), SVC(C=C, gamma=g)).fit(Htr, ytr)
        grid.append(dict(C=C, gamma=str(g), val_acc=accuracy_score(yva, m.predict(Hva))))
    grid = pd.DataFrame(grid)
    grid.round(4).to_csv(out / "svm_graella.csv", index=False)
    bs = grid.loc[grid.val_acc.idxmax()]
    bC, bG = float(bs.C), (bs.gamma if bs.gamma == "scale" else float(bs.gamma))
    piv = grid.pivot(index="C", columns="gamma", values="val_acc")[[str(g) for g in GAMMAS]]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
    vm = (piv.values.max() + piv.values.min()) / 2
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="k" if piv.values[i, j] > vm else "w")
    ax.set(xlabel="gamma", ylabel="C", title=f"SVM-RBF · accuracy a validation ({a.feature})")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "svm_graella.png", dpi=150); plt.close(fig)

    models = {
        "random_forest": ("Random Forest (200)", RandomForestClassifier(200, random_state=SEED, n_jobs=-1), "cap"),
        "gaussian_nb": ("Gaussian NB", GaussianNB(), "cap"),
        "knn": ("kNN (k=5)", make_pipeline(StandardScaler(), KNeighborsClassifier(5)), "StandardScaler"),
        "logreg": ("Regressió logística", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), "StandardScaler"),
        "svm": (f"SVM-RBF (C={bC:g}, γ={bG})", make_pipeline(StandardScaler(), SVC(C=bC, gamma=bG)), "StandardScaler"),
    }

    rows, per_class = [], []
    for key, (name, m, prep) in models.items():
        t0 = time.time(); m.fit(Htr, ytr); fit_s = time.time() - t0
        pv, pt = m.predict(Hva), m.predict(Htr)
        rows.append(dict(key=key, model=name, preprocessament=prep, val_acc=accuracy_score(yva, pv),
                         val_macro_f1=f1_score(yva, pv, average="macro"), train_acc=accuracy_score(ytr, pt),
                         fit_s=fit_s))
        pr, rc, f1c, sup = precision_recall_fscore_support(yva, pv, labels=range(len(genres)), zero_division=0)
        per_class += [dict(model=name, genere=genres[i], precision=pr[i], recall=rc[i], f1=f1c[i], suport=sup[i])
                      for i in range(len(genres))]
        cm = confusion_matrix(yva, pv, labels=range(len(genres)))
        pd.DataFrame(cm, index=genres, columns=genres).to_csv(out / f"matriu_{key}.csv")
        plot_confusion(yva, pv, genres, out / f"matriu_{key}.png",
                       f"{name} · {a.feature}\nval acc={rows[-1]['val_acc']:.3f}, macro F1={rows[-1]['val_macro_f1']:.3f}")

    df = pd.DataFrame(rows)
    df["overfit_gap"] = df.train_acc - df.val_acc
    df = df.sort_values("val_acc", ascending=False)
    df.round(4).to_csv(out / "metriques.csv", index=False)
    pd.DataFrame(per_class).round(4).to_csv(out / "metriques_per_classe.csv", index=False)
    save_json(out / "config.json", dict(
        feature=a.feature, **cfg, origen_configuracio=how, n_train=len(ytr), n_val=len(yva),
        preprocessament_comu="StandardScaler + K-Means (k) ajustats només amb frames de train -> histograma BoAW normalitzat",
        svm_triat=dict(C=bC, gamma=str(bG)), nota="Només l'SVM s'ajusta a validation; els altres tenen hiperparàmetres fixos"))
    print(df.drop(columns="key").round(3).to_string(index=False))

    d = df.iloc[::-1]
    ypos = np.arange(len(d)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(ypos + w / 2, d.val_acc, w, label="Accuracy (validation)", color="tab:blue")
    ax.barh(ypos - w / 2, d.val_macro_f1, w, label="Macro F1 (validation)", color="tab:orange")
    ax.scatter(d.train_acc, ypos, marker="D", color="k", zorder=3, label="Accuracy (train)")
    ax.set_yticks(ypos); ax.set_yticklabels(d.model)
    ax.axvline(0.10, color="gray", ls=":", label="Atzar")
    ax.set(xlim=(0, 1.02), xlabel="Mètrica", title=f"Comparació de classificadors · {a.feature} · k={cfg['k']}"
           + ("" if a.feature == "img" else f", n_fft={cfg['n_fft']}, ov={cfg['overlap']:.0%}"))
    ax.legend(loc="lower right", fontsize=8); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "comparacio.png", dpi=150); plt.close(fig)
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()
