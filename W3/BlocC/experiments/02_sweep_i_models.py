"""Escombrat BoAW (SENSE K-fold, en dues etapes) i classificadors (validació creuada SIMPLE, sense imbricat)
sobre el dataset reduït de 300 pistes, per a les DUES particions: per artista i aleatòria.

Per a cada estratègia de partició (artist, random) i cada característica (mfcc, mel):
  1. ESCOMBRAT (src/sweep.py) — una sola partició train -> validation, sense K-fold:
       etapa 1: k FIXA (K_FIX = 1000) i totes les combinacions n_fft × solapament
       etapa 2: les TOP_N (5) millors finestres × k ∈ {200, 500, 1000, 2000, 3000}
     -> la millor (n_fft, solapament, k) de cada característica i estratègia.
  2. CLASSIFICADORS — K-fold (5) sobre train+validation de l'estratègia (artist: agrupat per artista;
     random: estratificat). Per a cada model i CADA VALOR de la graella: s'entrena als 5 folds amb aquell valor i
     se'n fa la mitjana. Es comparen les mitjanes i l'estabilitat entre folds (std, mín, màx) dels millors.

Ús (des de l'arrel del repositori):
    python W3/BlocC/experiments/02_sweep_i_models.py                         # artist i random, mfcc i mel
    python W3/BlocC/experiments/02_sweep_i_models.py --strategies artist --features mfcc
    python W3/BlocC/experiments/02_sweep_i_models.py --skip-sweep            # només classificadors (amb l'escombrat existent)
    python W3/BlocC/experiments/02_sweep_i_models.py --plots-only            # refà gràfiques de l'escombrat
    python W3/BlocC/experiments/02_sweep_i_models.py --quick                 # graelles petites (prova)
Sortides: results/sweep/<estratègia>/<feature>/ i results/classifiers/<estratègia>/<feature>/
"""
import argparse
import itertools
import sys
import warnings
from pathlib import Path

BLOC_DIR = Path(__file__).resolve().parents[1]
if str(BLOC_DIR) not in sys.path:
    sys.path.insert(0, str(BLOC_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src import sweep, sweep_plots
from src.config import FEATURES, GENRES, K_FIX, RESULTS_DIR, STAGE2_KS, STRATEGIES, TOP_N, WINDOW_NFFTS, WINDOW_OVERLAPS, save_json
from src.cv import fold_histograms
from src.data import get_tracks, strategy_folds
from src.evaluation import paired_fold_diff
from src.models import MODEL_NAMES, make_cv_grids, make_from_params
from src.pipeline import resolve_config
from src.plots import plot_confusion

warnings.filterwarnings("ignore", category=FutureWarning)


def ptxt(p):
    return ", ".join(f"{k}={v}" for k, v in p.items())


def run_classifiers_feature(feature, strategy, quick=False):
    """Validació creuada simple per valor d'hiperparàmetre (mateixos folds per a tots els valors)."""
    cfg, how = resolve_config(feature, strategy=strategy)
    out = RESULTS_DIR / "classifiers" / strategy / feature
    out.mkdir(parents=True, exist_ok=True)
    tracks, y, genres, files = get_tracks(feature, cfg["n_fft"], cfg["overlap"])
    folds = strategy_folds(files, y, strategy)
    fd = fold_histograms(tracks, y, folds, cfg["k"])               # diccionari per fold, UNA sola vegada
    d = fd[0]["Htr"].shape[1]
    M = make_cv_grids(d, quick)

    rows, preds = [], {}
    for m, s in M.items():
        for prm in s["grid"]:
            pv = []
            for f in fd:
                clf = make_from_params(m, prm, d).fit(f["Htr"], f["ytr"])
                pr = clf.predict(f["Hva"]); pv.append(pr)
                rows.append(dict(model=m, params=ptxt(prm), **prm, es_default=prm == s["default"], fold=f["fold"],
                                 val_acc=accuracy_score(f["yva"], pr), val_macro_f1=f1_score(f["yva"], pr, average="macro"),
                                 train_acc=accuracy_score(f["ytr"], clf.predict(f["Htr"]))))
            preds[(m, ptxt(prm))] = pv
            acc = [r["val_acc"] for r in rows[-len(fd):]]
            print(f"[CLF {strategy} {feature}] {m:13s} {ptxt(prm):38s} acc={np.mean(acc):.3f} ± {np.std(acc, ddof=1):.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(out / "resultats_folds.csv", index=False)

    pcols = [c for c in ["C", "max_features", "min_samples_leaf", "gamma_f"] if c in df]
    g = (df.groupby(["model", "params"], sort=False)
           .agg(val_acc=("val_acc", "mean"), val_acc_std=("val_acc", "std"), val_acc_min=("val_acc", "min"),
                val_acc_max=("val_acc", "max"), val_macro_f1=("val_macro_f1", "mean"), train_acc=("train_acc", "mean"),
                es_default=("es_default", "first"), **{c: (c, "first") for c in pcols})
           .reset_index())
    g["overfit_gap"] = g.train_acc - g.val_acc
    g["rang_model"] = g.groupby("model").val_acc.rank(ascending=False, method="first").astype(int)

    def series(m, prm):
        return df[(df.model == m) & (df.params == prm)].sort_values("fold").val_acc.values

    dl, sl, vl = [], [], []
    for r in g.itertuples():
        bp = g[(g.model == r.model) & (g.rang_model == 1)].params.iloc[0]
        q = paired_fold_diff(series(r.model, r.params), series(r.model, bp))
        dl.append(q["mean"]); sl.append(q["se"])
        vl.append("millor" if r.params == bp else ("indistingible del millor" if q["verdict"] == "dins del soroll" else "pitjor"))
    g["delta_vs_millor_model"], g["se_delta"], g["veredicte"] = dl, sl, vl
    g.sort_values(["model", "rang_model"]).round(4).to_csv(out / "cerca_hiperparametres.csv", index=False)

    best = {m: g[(g.model == m) & (g.rang_model == 1)].iloc[0] for m in M}
    met = []
    for m, b in best.items():
        dflt = ptxt(M[m]["default"])
        q = paired_fold_diff(series(m, b.params), series(m, dflt))
        met.append(dict(model=m, model_nom=MODEL_NAMES[m], params=b.params, val_acc=b.val_acc, val_acc_std=b.val_acc_std,
                        val_acc_min=b.val_acc_min, val_acc_max=b.val_acc_max, val_macro_f1=b.val_macro_f1,
                        train_acc=b.train_acc, overfit_gap=b.overfit_gap, n_valors_provats=int((g.model == m).sum()),
                        n_indistingibles=int(((g.model == m) & (g.veredicte != "pitjor")).sum()),
                        default=dflt, default_val_acc=g[(g.model == m) & (g.params == dflt)].val_acc.iloc[0],
                        millora_vs_default_pts=q["mean"] * 100, veredicte_vs_default=q["verdict"]))
    met = pd.DataFrame(met).sort_values("val_acc", ascending=False)
    met.round(4).to_csv(out / "metriques.csv", index=False)

    comp = []
    for m1, m2 in itertools.combinations(met.model, 2):
        q = paired_fold_diff(series(m1, best[m1].params), series(m2, best[m2].params))
        comp.append(dict(model_a=MODEL_NAMES[m1], model_b=MODEL_NAMES[m2], delta_pts=q["mean"] * 100, se_pts=q["se"] * 100,
                         a_millor_en=f"{q['wins']}/{q['n']} folds", veredicte=q["verdict"]))
    comp = pd.DataFrame(comp)
    comp.round(2).to_csv(out / "comparacio_millors.csv", index=False)

    yt = np.concatenate([f["yva"] for f in fd]); per_class = []
    for m in M:
        pv = np.concatenate(preds[(m, best[m].params)])
        pr_, rc_, f1_, sup = precision_recall_fscore_support(yt, pv, labels=range(len(genres)), average=None, zero_division=0)
        per_class += [dict(model=MODEL_NAMES[m] + " (millor)", params=best[m].params, genere=genres[i], precision=pr_[i],
                           recall=rc_[i], f1=f1_[i], suport=sup[i]) for i in range(len(genres))]
        pd.DataFrame(confusion_matrix(yt, pv, labels=range(len(genres))), index=genres, columns=genres).to_csv(out / f"matriu_{m}.csv")
        plot_confusion(yt, pv, genres, out / f"matriu_{m}.png",
                       f"{MODEL_NAMES[m]} ({best[m].params}) · {feature} · split {strategy}\nout-of-fold acc={accuracy_score(yt, pv):.3f}")
    pd.DataFrame(per_class).round(4).to_csv(out / "metriques_per_classe.csv", index=False)

    grid_idx = {m: [ptxt(x) for x in M[m]["grid"]].index(best[m].params) for m in M}
    bh = {m: dict(params=M[m]["grid"][grid_idx[m]], cv_acc=float(best[m].val_acc), cv_acc_std=float(best[m].val_acc_std)) for m in M}
    save_json(out / "best_hyperparams.json", dict(config=cfg, origen_configuracio=how, estrategia=strategy, d=d, models=bh,
                                                   nota="cv_acc = mitjana dels 5 folds del valor triat (lleugerament optimista)."))
    save_json(out / "config.json", dict(feature=feature, estrategia=strategy, **cfg, origen_configuracio=how, folds=len(fd),
                                        protocol="validació creuada simple per valor d'hiperparàmetre (sense imbricat)",
                                        folds_tipus="StratifiedGroupKFold per artista" if strategy == "artist" else "StratifiedKFold",
                                        graelles={m: [ptxt(p_) for p_ in s["grid"]] for m, s in M.items()}))

    ttl = f"{feature} · split {strategy} · n_fft={cfg['n_fft']}, ov={cfg['overlap']:.0%}, k={cfg['k']}"
    ch = 1 / len(GENRES)
    for m, s in M.items():                                          # accuracy vs hiperparàmetre
        gm = g[g.model == m]
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        lines = [None] if "line" not in s else list(dict.fromkeys(gm[s["line"]]))
        for lv in lines:
            d_ = gm if lv is None else gm[gm[s["line"]] == lv]
            xs = d_[s["x"]].astype(float).values
            lab = "validació" if lv is None else f"{s['line']}={lv}"
            ax.errorbar(xs, d_.val_acc, yerr=d_.val_acc_std, marker="o", capsize=3, lw=2, label=lab + " (± std folds)")
            ax.plot(xs, d_.train_acc, ls=":", marker="D", ms=4, alpha=.6, color=ax.lines[-1].get_color(),
                    label=("train" if lv is None else f"train, {s['line']}={lv}"))
        b = best[m]
        ax.scatter([float(b[s["x"]])], [b.val_acc], s=160, facecolors="none", edgecolors="red", lw=2, zorder=4, label=f"millor: {b.params}")
        if m != "random_forest":
            ax.set_xscale("log")
        xv = sorted(gm[s["x"]].astype(float).unique())
        ax.set_xticks(xv); ax.set_xticklabels([f"{v:g}" for v in xv]); ax.minorticks_off()
        ax.axhline(ch, color="gray", ls=":", lw=1)
        ax.set(xlabel=s["x"], ylabel="Accuracy (mitjana dels folds)", ylim=(max(0, ch - .1), 1.02),
               title=f"{MODEL_NAMES[m]}: validació creuada per valor\n{ttl}")
        ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=2)
        fig.tight_layout(); fig.savefig(out / f"cerca_{m}.png", dpi=150); plt.close(fig)

    order = list(met.model)                                         # estabilitat entre folds dels millors
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for m in order:
        s_ = series(m, best[m].params)
        axes[0].plot(range(1, len(s_) + 1), s_, marker="o", label=f"{MODEL_NAMES[m]} ({best[m].params})")
    axes[0].set(xlabel="fold", ylabel="Accuracy de validació", title="Accuracy per fold dels millors valors")
    axes[0].set_xticks(range(1, len(fd) + 1)); axes[0].grid(alpha=.3); axes[0].legend(fontsize=7)
    data = [series(m, best[m].params) for m in order]
    axes[1].boxplot(data, showmeans=True)
    for i, s_ in enumerate(data):
        axes[1].scatter(np.full(len(s_), i + 1), s_, color="k", s=12, zorder=3)
    axes[1].set_xticks(range(1, len(order) + 1)); axes[1].set_xticklabels([MODEL_NAMES[m] for m in order], fontsize=8)
    axes[1].set(ylabel="Accuracy per fold", title="Dispersió entre folds i mitjana (triangle)"); axes[1].grid(axis="y", alpha=.3)
    fig.suptitle(ttl); fig.tight_layout(); fig.savefig(out / "folds.png", dpi=150); plt.close(fig)

    L = [f"# Classificadors · {feature} · split {strategy}", "",
         f"- Configuració BoAW: {cfg} ({how}) · d={d} · {len(fd)} folds "
         f"({'agrupats per artista' if strategy == 'artist' else 'estratificats, aleatoris'}), els mateixos per a tots els valors.",
         "- Protocol: validació creuada simple per valor d'hiperparàmetre (no imbricada). La mitjana del valor triat és "
         "lleugerament optimista; la xifra honesta és la del test (`03_comparacio_splits.py`).", "",
         "| Model | Millor valor | Accuracy ± std | mín–màx folds | Macro F1 | Train | Train−val | Default | Δ vs default | Indistingibles del millor |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in met.itertuples():
        L.append(f"| {r.model_nom} | {r.params} | {r.val_acc:.3f} ± {r.val_acc_std:.3f} | {r.val_acc_min:.3f}–{r.val_acc_max:.3f} | "
                 f"{r.val_macro_f1:.3f} | {r.train_acc:.3f} | {r.overfit_gap:.3f} | {r.default_val_acc:.3f} ({r.default}) | "
                 f"{r.millora_vs_default_pts:+.1f} pts ({r.veredicte_vs_default}) | {r.n_indistingibles}/{r.n_valors_provats} |")
    L += ["", "## Comparació aparellada entre els millors (mateixos folds)", "",
          "| A | B | Δ A−B (pts) | EE | A guanya | Veredicte |", "|---|---|---|---|---|---|"]
    for r in comp.itertuples():
        L.append(f"| {r.model_a} | {r.model_b} | {r.delta_pts:+.1f} | {r.se_pts:.1f} | {r.a_millor_en} | {r.veredicte} |")
    for m in M:
        gm = g[g.model == m].sort_values("rang_model")
        L += ["", f"## {MODEL_NAMES[m]}: tots els valors provats", "",
              "| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |", "|---|---|---|---|---|---|---|"]
        for r in gm.itertuples():
            L.append(f"| {r.rang_model} | {r.params}{' (default)' if r.es_default else ''} | {r.val_acc:.3f} ± {r.val_acc_std:.3f} | "
                     f"{r.val_acc_min:.3f}–{r.val_acc_max:.3f} | {r.train_acc:.3f} | {r.delta_vs_millor_model*100:+.1f} ({r.se_delta*100:.1f}) | {r.veredicte} |")
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(met.drop(columns=["model"]).round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    p.add_argument("--features", nargs="+", default=list(FEATURES), choices=list(FEATURES))
    p.add_argument("--skip-sweep", action="store_true", help="salta l'escombrat i usa la configuració existent")
    p.add_argument("--plots-only", action="store_true", help="només refà les gràfiques de l'escombrat")
    p.add_argument("--quick", action="store_true", help="graelles reduïdes")
    a = p.parse_args()

    k_fix = 300 if a.quick else K_FIX
    top = 2 if a.quick else TOP_N
    for st in a.strategies:
        if a.plots_only:
            for f in a.features:
                sweep.plots_only(f, st, k_fix, top)
            sweep_plots.set_strategy(st); sweep_plots.make_k_all()
            continue
        if not a.skip_sweep:
            for f in a.features:                                    # etapa 1: millors finestres amb k fixa
                sweep.run_stage1(f, st, k_fix, [512, 1024] if a.quick else WINDOW_NFFTS,
                                 [0.5, 0.75] if a.quick else WINDOW_OVERLAPS, top)
            for f in a.features:                                    # etapa 2: k sobre les millors de cada característica
                sweep.run_stage2(f, st, k_fix, [100, 300] if a.quick else STAGE2_KS, top)
            sweep_plots.set_strategy(st); sweep_plots.make_k_all()
        for f in a.features:
            run_classifiers_feature(f, st, quick=a.quick)


if __name__ == "__main__":
    main()
