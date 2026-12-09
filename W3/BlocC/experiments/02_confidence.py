"""D7/D10 — Nivells de confiança: amb quina seguretat prediu el model? Quan falla, és la 2a opció la bona?
Està ben calibrat? (Random Forest, probabilitats = fracció de vots dels arbres.)

Canvi respecte a W2: amb K-fold cada pista de train+validation és predita UNA vegada per un model que
NO l'ha vist (prediccions «out-of-fold»). L'anàlisi es fa sobre totes aquestes prediccions (≈ 850 pistes en lloc de 150).

Ús:
    python W3/BlocA/experiments/02_confidence.py --feature mfcc     # usa la millor configuració de l'escombrat
    python W3/BlocA/experiments/02_confidence.py --feature mel --n_fft 512 --overlap 0.5 --k 500   # manual

Sortida a W3/BlocA/results/confidence/<feature>/:
  01_histograma_confianca.png, 02_fiabilitat.png, 03_accuracy_cobertura.png, 04_top_k.png,
  05_matriu_confusio.png, resum.csv, parelles_confoses.csv, config.json
"""
import argparse
from collections import Counter

import _common
from _common import out_dir, resolve_config, save_json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import SEED
from src.cv import fold_histograms
from src.data import get_data
from src.evaluation import plot_confusion, top_k_accuracy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=["mfcc", "mel", "img"])
    p.add_argument("--n_fft", type=int, default=None)
    p.add_argument("--overlap", type=float, default=None)
    p.add_argument("--k", type=int, default=None)
    a = p.parse_args()
    cfg, how = resolve_config(a.feature, a.n_fft, a.overlap, a.k)
    out = out_dir("confidence", a.feature)

    # --- prediccions out-of-fold: probabilitats de cada pista quan és fold de validació ---
    tracks, y, genres, folds = get_data(a.feature, cfg["n_fft"], cfg["overlap"])
    fd = fold_histograms(tracks, y, folds, cfg["k"])
    proba, yva, acc_folds = [], [], []
    for f in fd:
        rf = RandomForestClassifier(300, random_state=SEED, n_jobs=-1).fit(f["Htr"], f["ytr"])
        pr = rf.predict_proba(f["Hva"])
        proba.append(pr); yva.append(f["yva"]); acc_folds.append(np.mean(pr.argmax(1) == f["yva"]))
    proba, yva = np.vstack(proba), np.concatenate(yva)

    order = np.argsort(-proba, axis=1)
    top1, top2 = order[:, 0], order[:, 1]
    conf = proba.max(1)                      # confiança = probabilitat de la 1a opció
    ok = top1 == yva
    err = ~ok
    p_true = proba[np.arange(len(yva)), yva]  # probabilitat que el model dóna al gènere correcte

    # calibratge (ECE): diferència entre confiança i accuracy real, per trams de confiança
    bins = np.linspace(0, 1, 11)
    cs, accs, cnt = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        if m.sum():
            cs.append(conf[m].mean()); accs.append(ok[m].mean()); cnt.append(m.sum())
    ece = float(np.sum(np.array(cnt) / len(conf) * np.abs(np.array(accs) - np.array(cs))))

    summary = dict(feature=a.feature, **cfg, n_oof=len(yva),
                   top1=ok.mean(), top1_std_folds=np.std(acc_folds, ddof=1),
                   top2=top_k_accuracy(proba, yva, 2), top3=top_k_accuracy(proba, yva, 3),
                   conf_quan_encerta=conf[ok].mean() if ok.any() else np.nan,
                   conf_quan_falla=conf[err].mean() if err.any() else np.nan,
                   segona_opcio_correcta_quan_falla=float(np.mean(top2[err] == yva[err])) if err.any() else np.nan,
                   prob_classe_correcta_quan_falla=p_true[err].mean() if err.any() else np.nan,
                   ece=ece)
    pd.DataFrame([summary]).round(4).to_csv(out / "resum.csv", index=False)
    save_json(out / "config.json", dict(feature=a.feature, **cfg, origen_configuracio=how,
                                        classificador="RandomForest(300 arbres) sobre histogrames BoAW",
                                        dades="K-fold sobre train+validation; prediccions out-of-fold"))
    for k_, v in summary.items():
        print(f"{k_:36s} {v}")

    # parelles de gèneres més confoses (real -> predit)
    pairs = Counter((genres[t], genres[q]) for t, q in zip(yva[err], top1[err]))
    pd.DataFrame([dict(real=t, predit=q, errors=n, percent_errors=n / max(1, err.sum()))
                  for (t, q), n in pairs.most_common()]).round(4).to_csv(out / "parelles_confoses.csv", index=False)

    ttl = f"{a.feature} · k={cfg['k']}" + ("" if a.feature == "img" else f", n_fft={cfg['n_fft']}, ov={cfg['overlap']:.0%}")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist([conf[ok], conf[err]], bins=bins, label=["encerta", "falla"], stacked=True, color=["tab:green", "tab:red"])
    ax.set(title=f"Confiança de la 1a opció\n{ttl}", xlabel="probabilitat de la classe triada", ylabel="# pistes")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "01_histograma_confianca.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="calibratge perfecte")
    ax.plot(cs, accs, "o-", label=f"model (ECE={ece:.3f})")
    ax.set(title=f"Diagrama de fiabilitat\n{ttl}", xlabel="confiança mitjana del bin", ylabel="accuracy real del bin")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out / "02_fiabilitat.png", dpi=150); plt.close(fig)

    srt = np.argsort(-conf)                                  # de més a menys segures
    cum = np.cumsum(ok[srt]) / np.arange(1, len(ok) + 1)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(np.arange(1, len(ok) + 1) / len(ok), cum, lw=2)
    ax.axhline(ok.mean(), color="gray", ls="--", label=f"accuracy global {ok.mean():.3f}")
    ax.set(title=f"Accuracy si només responem les més segures\n{ttl}",
           xlabel="fracció de pistes (de més a menys confiança)", ylabel="accuracy")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out / "03_accuracy_cobertura.png", dpi=150); plt.close(fig)

    ks = [1, 2, 3, 4, 5]
    vals = [top_k_accuracy(proba, yva, kk) for kk in ks]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.bar(ks, vals, color="tab:blue")
    for kk, v in zip(ks, vals):
        ax.text(kk, v + .01, f"{v:.2f}", ha="center")
    ax.set(title=f"Top-k accuracy\n{ttl}", xlabel="k", ylabel="accuracy", ylim=(0, 1.08))
    fig.tight_layout(); fig.savefig(out / "04_top_k.png", dpi=150); plt.close(fig)

    plot_confusion(yva, top1, genres, out / "05_matriu_confusio.png", f"Matriu de confusió (out-of-fold, per fila)\n{ttl}")
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()
