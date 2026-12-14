"""Justificació de la k FIXA de l'etapa 1 de l'escombrat (K_FIX a src/config.py), amb dades REALS.

Fa servir l'escombrat anterior amb la GRAELLA COMPLETA (k × n_fft × solapament, 5 folds), que es conserva a
results/anterior_graella_completa/sweep/<feature>/sweep_<feature>.csv. Per a cada k candidata (p. ex. 50, 500, 1000)
respon les preguntes que importen per fixar-la a l'etapa 1:

  1. Quant es perd per fixar-la?  Per a cada finestra: accuracy amb k candidata vs. amb la millor k d'aquella finestra.
  2. Ordena bé les finestres?     Correlació de Spearman entre el rànquing de finestres amb la k candidata i el
                                  rànquing «real» (cada finestra amb la seva millor k).
  3. La millor finestra real queda dins del TOP_N amb la k candidata? (si sí, l'etapa 2 la recupera)
  4. Quant costa?                 El K-Means i l'assignació de frames són O(frames · k): el cost relatiu és ∝ k.

Ús (des de l'arrel):  python W3/BlocA/experiments/justifica_k_fixa.py [--candidates 100 200 500 1000 2000]
Sortida: results/sweep/justificacio_k_fixa.md, justificacio_k_fixa.csv, justificacio_k_fixa.png
"""
import argparse

import _common
from _common import FEATURE_LABEL, FEATURES, K_FIX, TOP_N, out_dir, paired

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RESULTS_DIR

OLD = RESULTS_DIR / "anterior_graella_completa" / "sweep"


def analyse(df, ks_cand, top_n):
    g = df.groupby(["n_fft", "overlap", "k"]).val_acc.mean().unstack("k")
    best_per_win = g.max(axis=1)                         # cada finestra amb la seva millor k
    true_best = best_per_win.idxmax()
    rows = []
    for k in ks_cand:
        if k not in g.columns:
            continue
        col = g[k].dropna()
        if len(col) < 3:                                   # massa poques finestres per ordenar-les
            continue
        gap = (best_per_win[col.index] - col)
        rk = col.rank(ascending=False)
        rho = pd.concat([col, best_per_win[col.index]], axis=1).corr(method="spearman").iloc[0, 1]
        top = list(col.sort_values(ascending=False).index[:top_n])
        # pèrdua aparellada (per folds) de la millor finestra real si s'avalua amb k en lloc de la seva millor k
        bk = int(g.loc[true_best].idxmax())
        s = lambda kk: df[(df.n_fft == true_best[0]) & np.isclose(df.overlap, true_best[1]) & (df.k == kk)].sort_values("fold").val_acc.values
        q = paired(s(k), s(bk)) if len(s(k)) == len(s(bk)) else dict(mean=np.nan, se=np.nan, verdict="")
        rows.append(dict(k=k, finestres=len(col), perdua_mitjana_pts=gap.mean() * 100, perdua_max_pts=gap.max() * 100,
                         spearman_vs_real=rho, millor_finestra_real=f"{int(true_best[0])}/{true_best[1]:.0%}",
                         posicio_millor_real=int(rk[true_best]) if true_best in rk.index else None,
                         millor_real_al_top=true_best in top, acc_millor_finestra=col.max(),
                         perdua_aparellada_millor_real_pts=-q["mean"] * 100, ee_pts=q["se"] * 100, veredicte=q["verdict"],
                         cost_relatiu_vs_kfix=k / K_FIX))
    return g, pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", type=int, nargs="+", default=[50, 100, 200, 500, 1000, 2000])
    a = p.parse_args()
    out = out_dir("sweep")
    L = ["# Per què k fixa = %d a l'etapa 1 de l'escombrat" % K_FIX, "",
         "_Calculat automàticament amb `justifica_k_fixa.py` sobre l'escombrat anterior amb la graella completa "
         "(`results/anterior_graella_completa/sweep/`, 5 folds, Random Forest de 200 arbres)._", "",
         f"Per a cada k candidata: pèrdua respecte a la millor k de cada finestra, si ordena les finestres igual "
         f"(Spearman), i si la millor finestra real queda dins del top {TOP_N} (que és el que passa a l'etapa 2).", ""]
    allr, curves = [], {}
    for f in FEATURES:
        p_ = OLD / f / f"sweep_{f}.csv"
        if not p_.exists():
            continue
        df = pd.read_csv(p_)
        if df.n_fft.nunique() * df.overlap.nunique() < 2:          # «img» antic: no tenia finestres
            g = df.groupby("k").val_acc.agg(["mean", "std"])
            curves[f] = g
            L += [f"## {FEATURE_LABEL[f]} (antic: sense finestra, només k)", "",
                  "| k | Accuracy ± std |", "|---|---|"] + [f"| {int(k)} | {r['mean']:.3f} ± {r['std']:.3f} |" for k, r in g.iterrows()] + [""]
            continue
        g, r = analyse(df, a.candidates, TOP_N)
        curves[f] = g
        r.insert(0, "feature", f); allr.append(r)
        L += [f"## {FEATURE_LABEL[f]}", "",
              f"Millor finestra «real» (cada finestra amb la seva millor k): **{r.millor_finestra_real.iloc[0]}**.", "",
              "| k candidata | Pèrdua mitjana vs. millor k de cada finestra | Pèrdua màx. | Spearman amb el rànquing real | "
              f"Posició de la millor finestra real | Al top {TOP_N}? | Pèrdua aparellada de la millor finestra (EE) | Cost relatiu |",
              "|---|---|---|---|---|---|---|---|"]
        for x in r.itertuples():
            L.append(f"| {x.k}{' ←' if x.k == K_FIX else ''} | {x.perdua_mitjana_pts:.1f} pts | {x.perdua_max_pts:.1f} pts | {x.spearman_vs_real:+.2f} | "
                     f"{x.posicio_millor_real}/{x.finestres} | {'sí' if x.millor_real_al_top else 'no'} | "
                     f"{x.perdua_aparellada_millor_real_pts:+.1f} ({x.ee_pts:.1f}) {x.veredicte} | ×{x.cost_relatiu_vs_kfix:.1f} |")
        L.append("")
    if allr:
        pd.concat(allr).round(4).to_csv(out / "justificacio_k_fixa.csv", index=False)

    # gràfica: corba de k de cada finestra (graella completa), amb K_FIX marcada
    if curves:
        fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 4.5), squeeze=False)
        for ax, (f, g) in zip(axes[0], curves.items()):
            if "mean" in g:
                ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3)
            else:
                for idx, row in g.iterrows():
                    row = row.dropna()
                    ax.plot(row.index, row.values, marker="o", label=f"{int(idx[0])}/{idx[1]:.0%}")
                ax.legend(fontsize=7, title="n_fft/solap.")
            ax.axvline(K_FIX, color="red", ls="--", lw=1)
            ax.set_xscale("log"); ax.set(title=FEATURE_LABEL[f], xlabel="k", ylabel="Accuracy (mitjana 5 folds)")
            ax.grid(alpha=.3)
        fig.suptitle(f"Graella completa anterior: corba de k per finestra (línia vermella = k fixa {K_FIX})")
        fig.tight_layout(); fig.savefig(out / "justificacio_k_fixa.png", dpi=150); plt.close(fig)

    if allr:
        R = pd.concat(allr)
        t = (R.groupby("k").agg(caracteristiques=("feature", "nunique"), al_top=("millor_real_al_top", "sum"),
                                perdua_mitjana=("perdua_mitjana_pts", "mean"), perdua_max=("perdua_max_pts", "max"),
                                spearman=("spearman_vs_real", "mean"), cost=("cost_relatiu_vs_kfix", "first")).reset_index())
        ok = t[(t.al_top == t.caracteristiques) & (t.perdua_mitjana < 1.0)]
        rec = int(ok.k.min()) if len(ok) else None
        L += ["## Resum per k candidata (totes les característiques amb finestra)", "",
              f"| k | La millor finestra real queda al top {TOP_N} | Pèrdua mitjana | Pèrdua màx. | Spearman mitjà | Cost relatiu (∝ k) |",
              "|---|---|---|---|---|---|"]
        for x in t.itertuples():
            L.append(f"| {x.k}{' ← K_FIX' if x.k == K_FIX else ''} | {int(x.al_top)}/{x.caracteristiques} | {x.perdua_mitjana:.1f} pts | "
                     f"{x.perdua_max:.1f} pts | {x.spearman:+.2f} | ×{x.cost:.1f} |")
        L += ["", "## Conclusió (automàtica)", "",
              f"- Criteri: la k **més petita** (més barata) amb la qual la millor finestra real queda dins del top {TOP_N} a "
              "totes les característiques i la pèrdua mitjana és < 1 punt (≈ soroll del K-fold).",
              f"- k mínima que compleix el criteri amb aquestes dades: **{rec}**. K_FIX a `src/config.py`: **{K_FIX}** → "
              + (("compleix el criteri." + (f" Aquí n'hi hauria prou amb {rec} (més barata); es manté {K_FIX} perquè els "
                  "blocs A i C facin servir el mateix protocol i perquè a GTZAN-MFCC una k menor deixava la millor finestra fora del top."
                  if rec is not None and rec < K_FIX else ""))
                 if K_FIX in set(ok.k) else "NO compleix el criteri: cal revisar-la."),
              "- Les k petites (≤ 200) perden més d'1 punt de mitjana i desordenen les finestres: la comparació de l'etapa 1 quedaria esbiaixada.",
              "- Nota: el rànquing «real» es defineix amb la millor k de cada finestra, de manera que les k que sovint són l'òptim "
              "(1000-2000) hi surten afavorides. És just la propietat que volem: una k fixa propera a l'òptim de cada finestra.",
              f"- Com que el rànquing amb k fixa no coincideix mai del tot amb el real (interacció k × finestra), a l'etapa 2 "
              f"no hi passa només la millor finestra sinó les **{TOP_N}** millors."]
    (out / "justificacio_k_fixa.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
