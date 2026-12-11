"""D7 — Comparació directa MFCC vs Log-mel vs Imatge (ara amb SIFT).
La representació es compara amb l'accuracy a VALIDATION de l'escombrat (una sola partició, sense K-fold); els
classificadors, amb el K-fold de 03_classifiers.py.

Cada característica es compara amb la seva millor configuració de l'escombrat en dues etapes (etapa 2 si existeix;
si no, la millor de l'etapa 1 amb k fixa).

Ús (des de l'arrel, DESPRÉS d'haver executat 01_sweep.py [i opcionalment 02 i 03] per a cada característica):
    python W3/BlocA/experiments/04_compare_features.py

Llegeix W3/BlocA/results/{sweep,confidence,classifiers}/<feature>/ i escriu a W3/BlocA/results/comparison/:
  comparacio.csv · 01_millor_per_caracteristica.png · 02_corbes_k.png · 03_efecte_finestra.png
  04_classificadors_per_caracteristica.png · 05_top_k_per_caracteristica.png · 06_f1_per_genere.png · analisi.md
"""
import math

import _common
from _common import CFG_COLS, FEATURES, FEATURE_LABEL, K_FIX, cfg_label, chance, n_val, out_dir, sweep_stage_csv

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sweep_plots as sp
from src.config import RESULTS_DIR

COL = {"mfcc": "tab:blue", "mel": "tab:orange", "img": "tab:green"}
DIM = {"mfcc": 20, "mel": 40, "img": 128}
MODEL_NAME = {"random_forest": "Random Forest", "logreg": "Reg. logística", "svm": "SVM-RBF"}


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
    ch = chance()
    sw, st1 = {}, {}
    for f in FEATURES:
        p1, p2 = sweep_stage_csv(f, 1), sweep_stage_csv(f, 2)
        if p1.exists():
            d1 = pd.read_csv(p1); st1[f] = sp.aggregate(d1[d1.k == K_FIX])
        p = p2 if p2.exists() else (p1 if p1.exists() else None)
        if p is None:
            print(f"[AVÍS] No hi ha sweep per a '{f}'. Executa: python W3/BlocA/experiments/01_sweep.py --feature {f}")
        else:
            df = sp._fill(pd.read_csv(p))
            sw[f] = (df, sp.aggregate(df).sort_values("acc", ascending=False).reset_index(drop=True))
    if not sw:
        raise SystemExit("No hi ha cap sweep. Executa primer 01_sweep.py.")
    out = out_dir("comparison")
    feats = list(sw)

    # ---------------------------------------------------------------- taula resum
    rows = []
    for f, (df, g) in sw.items():
        b = g.iloc[0]
        se = float(b.acc_se)
        row = dict(feature=f, dim_frame=DIM[f], configuracio=sp.label(f, b), n_fft=int(b.n_fft), overlap=b.overlap,
                   sift_step=int(b.sift_step), sift_size=int(b.sift_size), k=int(b.k),
                   val_acc=b.acc, val_macro_f1=b.f1, se_binomial=se, n_val=int(b.n_val) if b.n_val == b.n_val else None)
        met = read("classifiers", f, "metriques.csv")
        if met is not None and "params" in met:
            top = met.sort_values("val_acc", ascending=False).iloc[0]
            row.update(millor_classificador=NAMES_OF(top.model), clf_params=top.params, clf_val_acc=top.val_acc,
                       clf_val_acc_std=top.val_acc_std, clf_val_macro_f1=top.val_macro_f1)
        conf = read("confidence", f, "resum.csv")
        if conf is not None:
            row.update(top2=conf.top2.iloc[0], top3=conf.top3.iloc[0])
        rows.append(row)
    summ = pd.DataFrame(rows).sort_values("val_acc", ascending=False)
    summ.round(4).to_csv(out / "comparacio.csv", index=False)
    print("\n=== COMPARACIÓ DE CARACTERÍSTIQUES (millor configuració de cadascuna, accuracy a validation) ===")
    print(summ.round(3).to_string(index=False))

    # ------------------------------------------------- 01 millor per característica
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(summ)); w = 0.38
    ci = 1.96 * summ.se_binomial.values
    ax.bar(x - w / 2, summ.val_acc, w, yerr=ci, capsize=4, label="Accuracy (IC 95%)", color=[COL[f] for f in summ.feature])
    ax.bar(x + w / 2, summ.val_macro_f1, w, label="Macro F1", color=[COL[f] for f in summ.feature], alpha=.45)
    for i, r in enumerate(summ.itertuples()):
        ax.text(i - w / 2, r.val_acc + ci[i] + .01, f"{r.val_acc:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{FEATURE_LABEL[r.feature]}\n{r.configuracio}\nk={r.k}" for r in summ.itertuples()], fontsize=8)
    ax.axhline(ch, color="gray", ls=":", label="Atzar")
    ax.set(ylabel="Accuracy a validation", title="Millor configuració de cada característica (RF)", ylim=(0, 1))
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "01_millor_per_caracteristica.png", dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ 02 corbes k
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for f, (df, g) in sw.items():
        b = g.iloc[0]
        d = g[(g[CFG_COLS] == b[CFG_COLS]).all(axis=1)].sort_values("k")
        ax.errorbar(d.k, d.acc, yerr=d.acc_std, marker="o", capsize=3, lw=2, color=COL[f], label=f"{FEATURE_LABEL[f]} · {sp.label(f, b)}")
    sp._logk(ax, sorted(set().union(*[set(g.k) for _, g in sw.values()])))
    ax.axhline(ch, color="gray", ls=":")
    ax.set(xlabel="k (mida del vocabulari)", ylabel="Accuracy validation (± EE)",
           title="Efecte de k segons la característica (etapa 2)\n(cadascuna amb la seva millor finestra / paràmetres SIFT)")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "02_corbes_k.png", dpi=150); plt.close(fig)

    # ------------------------------------------------------------- 03 efecte finestra (etapa 1, k fixa)
    wf = [f for f in feats if f != "img" and f in st1 and st1[f].n_fft.nunique() + st1[f].overlap.nunique() > 2]
    if wf:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for f in wf:
            g = st1[f]; b = g.loc[g.acc.idxmax()]
            d1 = g[np.isclose(g.overlap, b.overlap)].sort_values("n_fft")
            d2 = g[g.n_fft == b.n_fft].sort_values("overlap")
            axes[0].errorbar(np.log2(d1.n_fft), d1.acc, yerr=d1.acc_std, marker="o", capsize=3, color=COL[f],
                             label=f"{FEATURE_LABEL[f]} (ov={b.overlap:.0%})")
            axes[1].errorbar(d2.overlap * 100, d2.acc, yerr=d2.acc_std, marker="o", capsize=3, color=COL[f],
                             label=f"{FEATURE_LABEL[f]} (fft={int(b.n_fft)})")
        ffts = sorted(set().union(*[set(st1[f].n_fft) for f in wf]))
        axes[0].set_xticks(np.log2(ffts)); axes[0].set_xticklabels([int(x) for x in ffts])
        axes[0].set(xlabel="n_fft", ylabel=f"Accuracy validation (k={K_FIX})", title="Mida de finestra (etapa 1)")
        axes[1].set(xlabel="Solapament (%)", title="Solapament (etapa 1)")
        for a_ in axes:
            a_.grid(alpha=.3); a_.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "03_efecte_finestra.png", dpi=150); plt.close(fig)

    # ------------------------------------------- 04 classificadors per característica
    mets = {f: read("classifiers", f, "metriques.csv") for f in feats}
    mets = {f: m for f, m in mets.items() if m is not None and "params" in m}
    if mets:
        keys = list(MODEL_NAME)
        vals = {FEATURE_LABEL[f]: {MODEL_NAME[k]: m.set_index("model").val_acc.get(k, np.nan) for k in keys} for f, m in mets.items()}
        fig, ax = plt.subplots(figsize=(9, 4.8))
        grouped_bars(ax, [MODEL_NAME[k] for k in keys], [FEATURE_LABEL[f] for f in mets], vals, {FEATURE_LABEL[f]: COL[f] for f in mets})
        ax.axhline(ch, color="gray", ls=":")
        ax.set(ylabel="Accuracy (K-fold, millor valor de cada model)", ylim=(0, 1), title="Classificadors × característica (histogrames BoAW)")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(out / "04_classificadors_per_caracteristica.png", dpi=150); plt.close(fig)

    # ----------------------------------------------------------------- 05 top-k
    confs = {f: read("confidence", f, "resum.csv") for f in feats}
    confs = {f: c for f, c in confs.items() if c is not None}
    if confs:
        vals = {FEATURE_LABEL[f]: {"Top-1": c.top1.iloc[0], "Top-2": c.top2.iloc[0], "Top-3": c.top3.iloc[0]} for f, c in confs.items()}
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        grouped_bars(ax, ["Top-1", "Top-2", "Top-3"], [FEATURE_LABEL[f] for f in confs], vals, {FEATURE_LABEL[f]: COL[f] for f in confs})
        ax.set(ylabel="Accuracy (out-of-fold)", ylim=(0, 1.08), title="Top-k accuracy (Random Forest)")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(out / "05_top_k_per_caracteristica.png", dpi=150); plt.close(fig)

    # ------------------------------------------------------------ 06 F1 per gènere
    cols = {}
    for f, m in mets.items():
        pc = read("classifiers", f, "metriques_per_classe.csv")
        best = m.sort_values("val_acc", ascending=False).iloc[0].model
        full = {"random_forest": "Random Forest", "logreg": "Regressió logística", "svm": "SVM-RBF"}[best] + " (millor)"
        cols[f"{FEATURE_LABEL[f]}\n{MODEL_NAME[best]}"] = pc[pc.model == full].set_index("genere").f1
    if cols:
        M = pd.DataFrame(cols)
        fig, ax = plt.subplots(figsize=(1.8 * len(M.columns) + 3, 5))
        im = ax.imshow(M.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, fontsize=8)
        ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if M.values[i, j] < .6 else "k")
        ax.set_title("F1 per gènere (millor classificador de cada característica)")
        fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "06_f1_per_genere.png", dpi=150); plt.close(fig)
        M.round(3).to_csv(out / "f1_per_genere.csv")

    # ------------------------------------------------------------------ anàlisi md
    L = ["# Comparació automàtica de característiques", "",
         "_Cada característica es compara amb la seva millor configuració de l'escombrat en dues etapes (accuracy a validation, sense K-fold, RF). "
         "Xifres calculades automàticament; la interpretació va al README (D7)._", "",
         "| Característica | Dim./frame | Millor config | Accuracy | Macro F1 | EE binomial |", "|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        cfg = f"{r.configuracio}, k={r.k}"
        L.append(f"| {FEATURE_LABEL[r.feature]} | {r.dim_frame} | {cfg} | {r.val_acc:.3f} | {r.val_macro_f1:.3f} | {r.se_binomial:.3f} |")
    L.append("\n## Diferències entre característiques vs. soroll\n")
    rr = list(summ.itertuples())
    for a_, b_ in zip(rr, rr[1:]):
        d = a_.val_acc - b_.val_acc
        sed = math.sqrt(a_.se_binomial ** 2 + b_.se_binomial ** 2)
        verdict = "dins del soroll (no es pot afirmar que n'hi hagi una de millor)" if abs(d) < 1.96 * sed else "supera el soroll"
        L.append(f"- {FEATURE_LABEL[a_.feature]} − {FEATURE_LABEL[b_.feature]}: {d*100:+.1f} punts; marge ≈ ±{1.96*sed*100:.1f} punts → **{verdict}**.")
    L += ["", "## Precaucions", "",
          "- La millor configuració de cada característica s'ha triat amb la mateixa validation on es compara (150 pistes a GTZAN, EE ≈ 3.7 punts): optimisme igual per a totes, però real.",
          "- L'escombrat és en dues etapes (k fixa i després k sobre les millors): no s'han provat totes les combinacions; una configuració descartada a l'etapa 1 podria haver anat millor amb una altra k.",
          "- Les dimensions per frame difereixen (20, 40, 128): no és una comparació «a igual nombre de dimensions».",
          "- A la imatge, un «frame» és un descriptor SIFT 2D (no una columna com a W2): compareu amb els resultats de W2 (0.591) abans d'atribuir la millora al canvi.",
          "- Tot sobre GTZAN: la fuga per artista afecta per igual totes les característiques; el Bloc C (FMA per artista) i W4 ho aclariran."]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nResultats a {out}")


def NAMES_OF(key):
    return MODEL_NAME.get(key, key)


if __name__ == "__main__":
    main()
