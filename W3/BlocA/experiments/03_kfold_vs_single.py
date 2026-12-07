"""A3 — Per què K-fold: estimació amb UNA validació (W2, 150 pistes) vs K-fold (≈850 pistes).

Per a 2-3 configuracions de referència (baseline W1, millor de W2 i millor d'A2 si existeix) compara:
  * accuracy a la validació única de W2 (train 70% → val 15%)
  * accuracy K-fold (mitjana ± std entre folds) amb el diccionari ajustat DINS de cada fold
  * l'error estàndard de cada estimació i si l'ordre de les configuracions canvia

Ús:
    python W3/BlocA/experiments/03_kfold_vs_single.py
"""
import argparse
import json

import _common
from _common import out_dir, paired, save_json, summarize, fmt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import RESULTS_DIR, SEED
from src.cv import fold_histograms, score_folds
from src.data import get_data

RF = lambda: RandomForestClassifier(200, random_state=SEED, n_jobs=-1)


def configs():
    c = [("W1 baseline", dict(n_fft=2048, overlap=0.5, k=10)),
         ("W2 millor", dict(n_fft=512, overlap=0.5, k=500))]
    p = RESULTS_DIR / "A2_finestra" / "mfcc" / "best_config.json"
    if p.exists():
        b = json.loads(p.read_text())
        cfg = dict(n_fft=b["n_fft"], overlap=b["overlap"], k=b["k"])
        if cfg not in [x[1] for x in c]:
            c.append(("A2 millor", cfg))
    return c


def main():
    argparse.ArgumentParser().parse_args()
    out = out_dir("A3_kfold")
    rows, singles = [], {}
    for name, c in configs():
        D = get_data("mfcc", c["n_fft"], c["overlap"])
        # K-fold
        fd = fold_histograms(D["tracks"], D["y"], D["folds"], c["k"])
        for r in score_folds(fd, RF):
            rows.append(dict(cfg=name, **c, **r))
        # validació única de W2: train -> val
        fd1 = fold_histograms(D["tracks"], D["y"], [(D["split"]["train"], D["split"]["val"])], c["k"])
        s = score_folds(fd1, RF)[0]
        singles[name] = dict(acc=s["acc"], n_val=len(D["split"]["val"]), n_tv=len(D["tv"]))
        print(f"{name:12s} {c} · una validació={s['acc']:.3f} · K-fold={np.mean([r['acc'] for r in rows if r['cfg']==name]):.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "resultats_folds.csv", index=False)
    g = summarize(df, "cfg")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, r in enumerate(g.itertuples()):
        v = df[df.cfg == r.cfg].acc
        ax.scatter(np.full(len(v), i) + np.linspace(-.15, .15, len(v)), v, color="tab:blue", alpha=.6, label="folds" if i == 0 else None)
        ax.hlines(r.acc, i - .25, i + .25, color="tab:blue", lw=2, label="mitjana K-fold" if i == 0 else None)
        ax.scatter([i], [singles[r.cfg]["acc"]], marker="*", s=180, color="tab:red", zorder=3, label="validació única (W2)" if i == 0 else None)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(g.cfg); ax.set_ylabel("Accuracy"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8)
    ax.set_title("A3 · Una validació vs K-fold")
    fig.tight_layout(); fig.savefig(out / "01_una_validacio_vs_kfold.png", dpi=150); plt.close(fig)

    L = ["# Anàlisi automàtica A3 · K-fold vs validació única", "",
         "_Xifres calculades automàticament; la interpretació va al README del Bloc A (D9)._", "",
         "| Configuració | Paràmetres | Validació única | EE binomial (n≈150) | K-fold (mitjana ± std) | EE K-fold (std/√K) | EE binomial agrupat (n≈850) | Rang entre folds |",
         "|---|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        s = singles[r.cfg]; p = s["acc"]
        c = dict(configs())[r.cfg]
        v = df[df.cfg == r.cfg].acc
        L.append(f"| {r.cfg} | n_fft={c['n_fft']}, ov={c['overlap']:.0%}, k={c['k']} | {p:.3f} | ±{np.sqrt(p*(1-p)/s['n_val']):.3f} | "
                 f"{fmt(r.acc, r.acc_std)} | ±{r.acc_se:.3f} | ±{np.sqrt(r.acc*(1-r.acc)/s['n_tv']):.3f} | {v.min():.3f}–{v.max():.3f} |")
    names = list(g.cfg)
    L += ["", "## Diferències aparellades entre configuracions (mateixos folds)", "", "| A − B | Δ (pts) | EE | A millor en | veredicte |", "|---|---|---|---|---|"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            p = paired(df, "cfg", names[j], names[i])
            L.append(f"| {names[j]} − {names[i]} | {p['mean']*100:+.1f} | {p['se']*100:.1f} | {p['wins']}/{p['n']} folds | {p['verdict']} |")
    rk_single = sorted(singles, key=lambda n: -singles[n]["acc"]); rk_k = list(g.sort_values("acc", ascending=False).cfg)
    L += ["", f"- Ordre amb una validació: {' > '.join(rk_single)}", f"- Ordre amb K-fold: {' > '.join(rk_k)}",
          "- L'EE binomial agrupat (n≈850) és un indicador de la precisió assolible amb tot train+val; no té en compte la correlació entre folds.", "",
          "## Precaucions", "", "- K-fold redueix el soroll de la mesura però NO elimina la fuga per artista de GTZAN (aquesta només es veu al Bloc C).",
          "- Cada fold reajusta el diccionari (K-Means) només amb el train del fold: és més car però evita fuga."]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[4:4 + len(g) + 2]))
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()
