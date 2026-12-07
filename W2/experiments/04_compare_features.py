"""D4 — Comparació directa MFCC vs Log-mel vs Imatge d'espectrograma.

Ús (des de l'arrel, DESPRÉS d'haver executat 01_sweep.py [i opcionalment 02 i 03] per a cada característica):
    python W2/experiments/04_compare_features.py

Llegeix W2/results/{sweep,confidence,classifiers}/<feature>/ i escriu a W2/results/comparison/:
  comparacio.csv                           taula resum (millor config, accuracy, F1, millor classificador, top-k)
  01_millor_per_caracteristica.png         millor accuracy/F1 de cada característica (amb interval de confiança)
  02_corbes_k.png                          accuracy vs k de cada característica amb la seva millor finestra
  03_efecte_finestra.png                   efecte de n_fft i solapament (només MFCC i log-mel)
  04_classificadors_per_caracteristica.png cada classificador amb cada característica
  05_top_k_per_caracteristica.png          top-1/2/3 accuracy (confiança)
  06_f1_per_genere.png                     F1 per gènere del millor classificador de cada característica
  analisi.md                               xifres clau + si les diferències superen el soroll de la validació
"""
import math

import _common
from _common import FEATURES, FEATURE_LABEL, load_sweep, n_val, out_dir

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sweep_plots as sp
from src.config import RESULTS_DIR

COL = {"mfcc": "tab:blue", "mel": "tab:orange", "img": "tab:green"}
DIM = {"mfcc": 20, "mel": 40, "img": 64}
MODEL_NAME = {"random_forest": "Random Forest", "gaussian_nb": "Gaussian NB", "knn": "kNN (k=5)",
              "logreg": "Reg. logística", "svm": "SVM-RBF"}


def read(section, feature, name):
    p = RESULTS_DIR / section / feature / name
    return pd.read_csv(p) if p.exists() else None


def grouped_bars(ax, groups, series, values, colors=None, fmt="{:.2f}"):
    """values[s][g]: barres agrupades per `groups`, una sèrie per cada element de `series`."""
    n = len(series); w = 0.8 / n; x = np.arange(len(groups))
    for i, s in enumerate(series):
        v = [values[s].get(g, np.nan) for g in groups]
        bars = ax.bar(x + (i - (n - 1) / 2) * w, v, w, label=s, color=(colors or {}).get(s))
        for b, val in zip(bars, v):
            if not np.isnan(val):
                ax.text(b.get_x() + b.get_width() / 2, val + .005, fmt.format(val), ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(groups)


def main():
    nv = n_val()
    sw = {}
    for f in FEATURES:
        df = load_sweep(f)
        if df is None:
            print(f"[AVÍS] No hi ha sweep per a '{f}'. Executa: python W2/experiments/01_sweep.py --feature {f}")
        else:
            sw[f] = (df, sp.aggregate(df))
    if not sw:
        raise SystemExit("No hi ha cap sweep. Executa primer 01_sweep.py.")
    out = out_dir("comparison")
    feats = list(sw)

    # ---------------------------------------------------------------- taula resum
    rows = []
    for f, (df, g) in sw.items():
        b = g.loc[g.acc.idxmax()]
        se = math.sqrt(b.acc * (1 - b.acc) / nv) if nv else float("nan")
        row = dict(feature=f, dim_frame=DIM[f], n_fft=int(b.n_fft) if f != "img" else "-",
                   overlap=b.overlap if f != "img" else "-", k=int(b.k),
                   val_acc=b.acc, std_llavors=b.acc_std, val_macro_f1=b.f1, se_binomial=se,
                   n_llavors=df.seed.nunique())
        met = read("classifiers", f, "metriques.csv")
        if met is not None:
            top = met.sort_values("val_acc", ascending=False).iloc[0]
            row.update(millor_classificador=top.model, clf_val_acc=top.val_acc, clf_val_macro_f1=top.val_macro_f1)
        conf = read("confidence", f, "resum.csv")
        if conf is not None:
            row.update(top2=conf.top2.iloc[0], top3=conf.top3.iloc[0])
        rows.append(row)
    summ = pd.DataFrame(rows).sort_values("val_acc", ascending=False)
    summ.round(4).to_csv(out / "comparacio.csv", index=False)
    print("\n=== COMPARACIÓ DE CARACTERÍSTIQUES (millor configuració de cadascuna, validation) ===")
    print(summ.round(3).to_string(index=False))

    # ------------------------------------------------- 01 millor per característica
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(summ)); w = 0.38
    ci = 1.96 * summ.se_binomial.fillna(0).values
    ax.bar(x - w / 2, summ.val_acc, w, yerr=ci, capsize=4, label="Accuracy (IC 95%)",
           color=[COL[f] for f in summ.feature])
    ax.bar(x + w / 2, summ.val_macro_f1, w, label="Macro F1", color=[COL[f] for f in summ.feature], alpha=.45)
    for i, r in enumerate(summ.itertuples()):
        ax.text(i - w / 2, r.val_acc + ci[i] + .01, f"{r.val_acc:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{FEATURE_LABEL[r.feature]}\nk={r.k}" + ("" if r.feature == "img" else f"\nfft={r.n_fft}, ov={r.overlap:.0%}")
                        for r in summ.itertuples()], fontsize=8)
    ax.axhline(0.10, color="gray", ls=":", label="Atzar")
    ax.set(ylabel="Validation", title="Millor configuració de cada característica (RF)", ylim=(0, 1))
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "01_millor_per_caracteristica.png", dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ 02 corbes k
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for f, (df, g) in sw.items():
        b = g.loc[g.acc.idxmax()]
        d = sp.sel(g, int(b.n_fft), b.overlap).sort_values("k")
        lbl = FEATURE_LABEL[f] + ("" if f == "img" else f" · fft={int(b.n_fft)}, ov={b.overlap:.0%}")
        ax.errorbar(d.k, d.acc, yerr=d.acc_std, marker="o", capsize=3, lw=2, color=COL[f], label=lbl)
    sp._logk(ax, sorted(set().union(*[set(g.k) for _, g in sw.values()])))
    ax.axhline(0.10, color="gray", ls=":")
    ax.set(xlabel="k (mida del vocabulari)", ylabel="Accuracy (validation)",
           title="Efecte de k segons la característica\n(cadascuna amb la seva millor finestra)")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "02_corbes_k.png", dpi=150); plt.close(fig)

    # ------------------------------------------------------------- 03 efecte finestra
    wf = [f for f in feats if f != "img" and sw[f][1].n_fft.nunique() + sw[f][1].overlap.nunique() > 2]
    if wf:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for f in wf:
            g = sw[f][1]; b = g.loc[g.acc.idxmax()]
            d1 = sp.sel(g, overlap=b.overlap, k=int(b.k)).sort_values("n_fft")
            d2 = sp.sel(g, n_fft=int(b.n_fft), k=int(b.k)).sort_values("overlap")
            axes[0].errorbar(np.log2(d1.n_fft), d1.acc, yerr=d1.acc_std, marker="o", capsize=3, color=COL[f],
                             label=f"{FEATURE_LABEL[f]} (k={int(b.k)}, ov={b.overlap:.0%})")
            axes[1].errorbar(d2.overlap * 100, d2.acc, yerr=d2.acc_std, marker="o", capsize=3, color=COL[f],
                             label=f"{FEATURE_LABEL[f]} (k={int(b.k)}, fft={int(b.n_fft)})")
        ffts = sorted(set().union(*[set(sw[f][1].n_fft) for f in wf]))
        axes[0].set_xticks(np.log2(ffts)); axes[0].set_xticklabels(ffts)
        axes[0].set(xlabel="n_fft", ylabel="Accuracy (validation)", title="Mida de finestra")
        axes[1].set(xlabel="Solapament (%)", title="Solapament")
        for a_ in axes:
            a_.grid(alpha=.3); a_.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "03_efecte_finestra.png", dpi=150); plt.close(fig)

    # ------------------------------------------- 04 classificadors per característica
    mets = {f: read("classifiers", f, "metriques.csv") for f in feats}
    mets = {f: m for f, m in mets.items() if m is not None}
    if mets:
        keys = [k for k in MODEL_NAME if any(k in set(m.key) for m in mets.values())]
        vals = {FEATURE_LABEL[f]: {MODEL_NAME[k]: m.set_index("key").val_acc.get(k, np.nan) for k in keys}
                for f, m in mets.items()}
        fig, ax = plt.subplots(figsize=(10, 4.8))
        grouped_bars(ax, [MODEL_NAME[k] for k in keys], [FEATURE_LABEL[f] for f in mets], vals,
                     {FEATURE_LABEL[f]: COL[f] for f in mets})
        ax.axhline(0.10, color="gray", ls=":")
        ax.set(ylabel="Accuracy (validation)", ylim=(0, 1), title="Classificadors × característica (histogrames BoAW)")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(out / "04_classificadors_per_caracteristica.png", dpi=150); plt.close(fig)

    # ----------------------------------------------------------------- 05 top-k
    confs = {f: read("confidence", f, "resum.csv") for f in feats}
    confs = {f: c for f, c in confs.items() if c is not None}
    if confs:
        vals = {FEATURE_LABEL[f]: {"Top-1": c.top1.iloc[0], "Top-2": c.top2.iloc[0], "Top-3": c.top3.iloc[0]}
                for f, c in confs.items()}
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        grouped_bars(ax, ["Top-1", "Top-2", "Top-3"], [FEATURE_LABEL[f] for f in confs], vals,
                     {FEATURE_LABEL[f]: COL[f] for f in confs})
        ax.set(ylabel="Accuracy (validation)", ylim=(0, 1.08), title="Top-k accuracy (Random Forest)")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(out / "05_top_k_per_caracteristica.png", dpi=150); plt.close(fig)

    # ------------------------------------------------------------ 06 F1 per gènere
    cols = {}
    for f in mets:
        pc = read("classifiers", f, "metriques_per_classe.csv")
        best_model = mets[f].sort_values("val_acc", ascending=False).iloc[0].model
        cols[f"{FEATURE_LABEL[f]}\n{best_model}"] = pc[pc.model == best_model].set_index("genere").f1
    if cols:
        M = pd.DataFrame(cols)
        fig, ax = plt.subplots(figsize=(1.8 * len(M.columns) + 3, 5))
        im = ax.imshow(M.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, fontsize=8)
        ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="w" if M.values[i, j] < .6 else "k")
        ax.set_title("F1 per gènere (millor classificador de cada característica)")
        fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "06_f1_per_genere.png", dpi=150); plt.close(fig)
        M.round(3).to_csv(out / "f1_per_genere.csv")

    # ------------------------------------------------------------------ anàlisi md
    L = ["# Comparació automàtica de característiques", "",
         "_Cada característica es compara amb la seva millor configuració triada a validation (RF). "
         "Xifres calculades automàticament; la interpretació va al README (D4)._", "",
         "| Característica | Dim./frame | Millor config | Val acc | Macro F1 | Std llavors |", "|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        cfg = f"k={r.k}" + ("" if r.feature == "img" else f", fft={r.n_fft}, ov={r.overlap:.0%}")
        L.append(f"| {FEATURE_LABEL[r.feature]} | {r.dim_frame} | {cfg} | {r.val_acc:.3f} | {r.val_macro_f1:.3f} | {r.std_llavors:.3f} |")
    L.append("\n## Diferències entre característiques vs. soroll de la validació\n")
    rr = list(summ.itertuples())
    for a_, b_ in zip(rr, rr[1:]):
        d = a_.val_acc - b_.val_acc
        sed = math.sqrt(a_.se_binomial ** 2 + b_.se_binomial ** 2) if nv else float("nan")
        verdict = "dins del soroll (no es pot afirmar que n'hi hagi una de millor)" if abs(d) < 1.96 * sed else "supera el soroll"
        L.append(f"- {FEATURE_LABEL[a_.feature]} − {FEATURE_LABEL[b_.feature]}: {d*100:+.1f} punts; "
                 f"marge ≈ ±{1.96*sed*100:.1f} punts → **{verdict}**.")
    L += ["", "_Marge calculat com a error estàndard binomial de cada accuracy (n = pistes de validation), "
          "combinat sense aparellar: és conservador perquè les dues avaluacions usen les mateixes pistes._", "",
          "## Precaucions", "",
          "- La millor configuració de cada característica s'ha triat a la mateixa validation on es compara: optimisme igual per a totes, però real.",
          "- MFCC (20), log-mel (40) i imatge (64) tenen dimensions de frame diferents; no és una comparació «a igual nombre de dimensions».",
          "- Les imatges de Kaggle són espectrogrames ja renderitzats (colormap → escala de grisos, possibles marges): poden perdre informació respecte al log-mel de l'àudio.",
          "- Tot sobre GTZAN: la fuga per artista afecta per igual totes les característiques; el test fora de distribució (W4) és el que ho aclarirà."]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nResultats a {out}")


if __name__ == "__main__":
    main()
