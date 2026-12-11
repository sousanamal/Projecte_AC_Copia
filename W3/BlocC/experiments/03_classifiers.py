"""D10 — Els 3 millors classificadors de W2 (Regressió logística, Random Forest, SVM-RBF) amb VALIDACIÓ CREUADA
SIMPLE per hiperparàmetre (sense K-fold imbricat).

Procediment (per a cada característica, amb la millor configuració BoAW de l'escombrat):
  1. Es calculen UNA vegada els histogrames BoAW dels 5 folds (diccionari K-Means reajustat dins de cada fold).
  2. Per a cada model i per a cada valor (o combinació) d'hiperparàmetres de la graella:
       s'entrena als 5 folds amb AQUELL valor, es mesura l'accuracy de validació de cada fold i se'n fa la mitjana.
     Tots els valors fan servir els MATEIXOS folds -> les comparacions són aparellades.
  3. Es comparen les mitjanes i l'ESTABILITAT entre folds (std, mínim, màxim) i, per a cada model, es tria el valor
     amb la millor mitjana. Finalment es comparen els tres millors entre ells (aparellat per folds).

Per què no imbricat: la guia ho demana així (és més senzill i 3× més ràpid). El preu és que la mitjana del valor
triat és lleugerament OPTIMISTA (s'ha triat el màxim de diverses mitjanes sobre els mateixos folds). Per això
l'analisi mostra si el millor és distingible dels altres valors, i la xifra honesta serà la del TEST (W4).

GRAELLES I PER QUÈ (vegeu també el README, D10):
  Regressió logística · C ∈ {0.001, 0.01, 0.1, 1, 10, 100}
      C és l'únic hiperparàmetre rellevant (força de la regularització L2; petit = més regularització). Escala
      logarítmica perquè l'efecte és multiplicatiu. Inclou el valor de W2 (C=1). Amb train ≈ 1.0 a W2 esperem
      que valors petits redueixin el sobreajust; 100 comprova la vora poc regularitzada.
  Random Forest (300 arbres) · max_features ∈ {sqrt, 0.1, 0.3} × min_samples_leaf ∈ {1, 3, 5}
      El nombre d'arbres no s'ajusta (més arbres mai empitjora, només costa temps). max_features decideix quantes
      paraules es miren a cada divisió (sqrt(1000) ≈ 32 = 3% vs 10% vs 30%): arbres més o menys diferents entre ells.
      min_samples_leaf limita la profunditat (fulles amb ≥ n pistes) i és la manera directa de regularitzar.
      max_depth es treu: és redundant amb min_samples_leaf. Inclou el valor de W2 (sqrt, 1).
  SVM-RBF · C ∈ {1, 10, 100} × gamma = f/d amb f ∈ {0.03, 0.1, 0.3, 1}  (d = k, dimensió de l'histograma)
      C = cost dels errors al train (gran = frontera més ajustada); gamma = abast del nucli (gran = més local).
      Després de l'StandardScaler, gamma='scale' ≈ 1/d (f=1, el valor de W2): a W2 la graella absoluta mai va
      explorar per sota. f ≤ 1 explora nuclis més amples (més suaus).

Ús:
    python W3/BlocC/experiments/03_classifiers.py --feature mfcc     # usa la millor configuració de l'escombrat
    python W3/BlocC/experiments/03_classifiers.py --feature mfcc --quick

Sortida a W3/BlocC/results/classifiers/<feature>/:
  cerca_hiperparametres.csv (una fila per valor provat), resultats_folds.csv (una fila per valor i fold),
  metriques.csv (el millor de cada model), comparacio_millors.csv (aparellat entre models), best_hyperparams.json,
  config.json, metriques_per_classe.csv, matriu_<model>.csv/png, cerca_<model>.png, comparacio.png, folds.png, analisi.md
"""
import argparse
import itertools
import warnings

import _common
from _common import cfg_label, chance, out_dir, paired, resolve_config, save_json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import SEED
from src.cv import fold_histograms
from src.data import get_data_cfg
from src.evaluation import plot_confusion

warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn ≥ 1.10 avisa que C de LogisticRegression canviarà de nom
NAMES = {"logreg": "Regressió logística", "random_forest": "Random Forest", "svm": "SVM-RBF"}


def make_models(d, quick=False):
    """Per a cada model: com es construeix a partir d'un diccionari de paràmetres, la graella i el valor de W2."""
    C_lr = [0.01, 0.1, 1, 10] if quick else [0.001, 0.01, 0.1, 1, 10, 100]
    mf = ["sqrt", 0.3] if quick else ["sqrt", 0.1, 0.3]
    leaf = [1, 5] if quick else [1, 3, 5]
    C_svm = [1, 10] if quick else [1, 10, 100]
    gf = [0.1, 1] if quick else [0.03, 0.1, 0.3, 1]
    return {
        "logreg": dict(
            make=lambda p: make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=5000)),
            grid=[{"C": c} for c in C_lr], default={"C": 1}, x="C"),
        "random_forest": dict(
            make=lambda p: RandomForestClassifier(300, max_features=p["max_features"],
                                                  min_samples_leaf=p["min_samples_leaf"], random_state=SEED, n_jobs=-1),
            grid=[{"max_features": a, "min_samples_leaf": b} for a, b in itertools.product(mf, leaf)],
            default={"max_features": "sqrt", "min_samples_leaf": 1}, x="min_samples_leaf", line="max_features"),
        "svm": dict(
            make=lambda p: make_pipeline(StandardScaler(), SVC(C=p["C"], gamma=p["gamma_f"] / d)),
            grid=[{"C": c, "gamma_f": f} for c, f in itertools.product(C_svm, gf)],
            default={"C": 10, "gamma_f": 1}, x="gamma_f", line="C"),
    }


def ptxt(p):
    return ", ".join(f"{k}={v}" for k, v in p.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=_common.FEATURES)
    p.add_argument("--n_fft", type=int, default=None)
    p.add_argument("--overlap", type=float, default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="graelles petites")
    a = p.parse_args()
    cfg, how = resolve_config(a.feature, a.n_fft, a.overlap, a.k)
    out = out_dir("classifiers", a.feature)
    for old in ["hiperparametres_per_fold.json"]:                    # fitxer de la versió imbricada (ja no s'usa)
        (out / old).unlink(missing_ok=True)

    tracks, y, genres, folds = get_data_cfg(a.feature, cfg)
    fd = fold_histograms(tracks, y, folds, cfg["k"])                 # diccionari per fold, UNA sola vegada
    d = fd[0]["Htr"].shape[1]
    M = make_models(d, a.quick)

    # ---------------- validació creuada: per a cada model i cada valor, els 5 folds ----------------
    rows, preds = [], {}
    for m, s in M.items():
        for prm in s["grid"]:
            pv = []
            for f in fd:
                clf = s["make"](prm).fit(f["Htr"], f["ytr"])
                pr = clf.predict(f["Hva"]); pv.append(pr)
                rows.append(dict(model=m, params=ptxt(prm), **prm, es_default=prm == s["default"], fold=f["fold"],
                                 val_acc=accuracy_score(f["yva"], pr), val_macro_f1=f1_score(f["yva"], pr, average="macro"),
                                 train_acc=accuracy_score(f["ytr"], clf.predict(f["Htr"]))))
            preds[(m, ptxt(prm))] = pv
            acc = [r["val_acc"] for r in rows[-len(fd):]]
            print(f"{m:14s} {ptxt(prm):35s} acc={np.mean(acc):.3f} ± {np.std(acc, ddof=1):.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(out / "resultats_folds.csv", index=False)

    # ---------------- resum per valor: mitjana i estabilitat entre folds ----------------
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

    # diferència aparellada de cada valor respecte al millor del seu model
    dl, sl, vl = [], [], []
    for r in g.itertuples():
        bp = g[(g.model == r.model) & (g.rang_model == 1)].params.iloc[0]
        q = paired(series(r.model, r.params), series(r.model, bp))
        dl.append(q["mean"]); sl.append(q["se"])
        vl.append("millor" if r.params == bp else ("indistingible del millor" if q["verdict"] == "dins del soroll" else "pitjor"))
    g["delta_vs_millor_model"], g["se_delta"], g["veredicte"] = dl, sl, vl
    g.sort_values(["model", "rang_model"]).round(4).to_csv(out / "cerca_hiperparametres.csv", index=False)

    best = {m: g[(g.model == m) & (g.rang_model == 1)].iloc[0] for m in M}
    met = []
    for m, b in best.items():
        dflt = ptxt(M[m]["default"])
        q = paired(series(m, b.params), series(m, dflt))
        met.append(dict(model=m, model_nom=NAMES[m], params=b.params, val_acc=b.val_acc, val_acc_std=b.val_acc_std,
                        val_acc_min=b.val_acc_min, val_acc_max=b.val_acc_max, val_macro_f1=b.val_macro_f1,
                        train_acc=b.train_acc, overfit_gap=b.overfit_gap, n_valors_provats=int((g.model == m).sum()),
                        n_indistingibles=int(((g.model == m) & (g.veredicte != "pitjor")).sum()),
                        default_W2=dflt, default_val_acc=g[(g.model == m) & (g.params == dflt)].val_acc.iloc[0],
                        millora_vs_default_pts=q["mean"] * 100, veredicte_vs_default=q["verdict"]))
    met = pd.DataFrame(met).sort_values("val_acc", ascending=False)
    met.round(4).to_csv(out / "metriques.csv", index=False)

    # comparació aparellada entre els millors de cada model
    comp = []
    for m1, m2 in itertools.combinations(met.model, 2):
        q = paired(series(m1, best[m1].params), series(m2, best[m2].params))
        comp.append(dict(model_a=NAMES[m1], model_b=NAMES[m2], delta_pts=q["mean"] * 100, se_pts=q["se"] * 100,
                         a_millor_en=f"{q['wins']}/{q['n']} folds", veredicte=q["verdict"]))
    comp = pd.DataFrame(comp)
    comp.round(2).to_csv(out / "comparacio_millors.csv", index=False)

    # ---------------- per classe i matrius de confusió (out-of-fold, millor valor de cada model) ----------------
    yt = np.concatenate([f["yva"] for f in fd]); per_class = []
    for m in M:
        pv = np.concatenate(preds[(m, best[m].params)])
        pr_, rc_, f1_, sup = precision_recall_fscore_support(yt, pv, labels=range(len(genres)), average=None, zero_division=0)
        per_class += [dict(model=NAMES[m] + " (millor)", params=best[m].params, genere=genres[i], precision=pr_[i],
                           recall=rc_[i], f1=f1_[i], suport=sup[i]) for i in range(len(genres))]
        pd.DataFrame(confusion_matrix(yt, pv, labels=range(len(genres))), index=genres, columns=genres).to_csv(out / f"matriu_{m}.csv")
        plot_confusion(yt, pv, genres, out / f"matriu_{m}.png",
                       f"{NAMES[m]} ({best[m].params}) · {a.feature}\nout-of-fold acc={accuracy_score(yt, pv):.3f}")
    pd.DataFrame(per_class).round(4).to_csv(out / "metriques_per_classe.csv", index=False)

    bh = {m: dict(params={k: (v.item() if hasattr(v, "item") else v) for k, v in M[m]["grid"][[ptxt(x) for x in M[m]["grid"]].index(best[m].params)].items()},
                  cv_acc=float(best[m].val_acc), cv_acc_std=float(best[m].val_acc_std)) for m in M}
    if "gamma_f" in bh["svm"]["params"]:
        bh["svm"]["params"]["gamma"] = bh["svm"]["params"]["gamma_f"] / d
    save_json(out / "best_hyperparams.json", dict(config=cfg, origen_configuracio=how, d=d, models=bh,
                                                   nota="cv_acc = mitjana dels 5 folds del valor triat: lleugerament optimista (s'ha triat el màxim)."))
    save_json(out / "config.json", dict(feature=a.feature, **cfg, origen_configuracio=how, folds=len(fd),
                                        protocol="validació creuada simple: cada valor d'hiperparàmetre s'avalua amb els mateixos K folds; es compara la mitjana i la std entre folds",
                                        preprocessament_comu="StandardScaler + K-Means ajustats només amb frames de train de cada fold -> histograma BoAW",
                                        graelles={m: [ptxt(p_) for p_ in s["grid"]] for m, s in M.items()}))

    ttl = f"{a.feature} · {cfg_label(a.feature, cfg)}"
    ch = chance()
    # ---------------- gràfica per model: accuracy vs hiperparàmetre ----------------
    for m, s in M.items():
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
        ax.set_xticks(sorted(gm[s["x"]].astype(float).unique()))
        ax.set_xticklabels([f"{v:g}" for v in sorted(gm[s["x"]].astype(float).unique())])
        ax.minorticks_off()
        ax.axhline(ch, color="gray", ls=":", lw=1)
        xl = {"C": "C (log)", "min_samples_leaf": "min_samples_leaf", "gamma_f": "f (gamma = f/d, log)"}[s["x"]]
        ax.set(xlabel=xl, ylabel="Accuracy (mitjana dels folds)", ylim=(max(0, ch - .05), 1.02),
               title=f"{NAMES[m]}: validació creuada per valor\n{ttl}")
        ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=2)
        fig.tight_layout(); fig.savefig(out / f"cerca_{m}.png", dpi=150); plt.close(fig)

    # ---------------- comparació dels millors (i del default de W2) ----------------
    fig, ax = plt.subplots(figsize=(8.5, 5)); w = 0.36
    order = list(met.model)
    for i, (lbl, c) in enumerate([("default W2", "tab:gray"), ("millor valor", "tab:blue")]):
        vals, errs, trs = [], [], []
        for m in order:
            prm = ptxt(M[m]["default"]) if i == 0 else best[m].params
            r = g[(g.model == m) & (g.params == prm)].iloc[0]
            vals.append(r.val_acc); errs.append(r.val_acc_std); trs.append(r.train_acc)
        xs = np.arange(len(order)) + (i - .5) * w
        ax.bar(xs, vals, w, yerr=errs, capsize=3, label=lbl, color=c)
        ax.scatter(xs, trs, marker="D", color="k", zorder=3, label="accuracy train" if i == 0 else None)
        for x_, v_ in zip(xs, vals):
            ax.text(x_, v_ + .015, f"{v_:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{NAMES[m]}\n{best[m].params}" for m in order], fontsize=8)
    ax.axhline(ch, color="gray", ls=":")
    ax.set(ylabel="Accuracy (mitjana ± std entre folds)", ylim=(0, 1.08), title=f"Classificadors · {ttl}")
    ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "comparacio.png", dpi=150); plt.close(fig)

    # ---------------- estabilitat entre folds dels millors ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for m in order:
        s_ = series(m, best[m].params)
        axes[0].plot(range(1, len(s_) + 1), s_, marker="o", label=f"{NAMES[m]} ({best[m].params})")
    axes[0].set(xlabel="fold", ylabel="Accuracy de validació", title="Accuracy per fold dels millors valors\n(línies paral·leles = el fold pesa més que el model)")
    axes[0].set_xticks(range(1, len(fd) + 1)); axes[0].grid(alpha=.3); axes[0].legend(fontsize=7)
    data = [series(m, best[m].params) for m in order]
    axes[1].boxplot(data, showmeans=True)
    for i, s_ in enumerate(data):
        axes[1].scatter(np.full(len(s_), i + 1), s_, color="k", s=12, zorder=3)
    axes[1].set_xticks(range(1, len(order) + 1)); axes[1].set_xticklabels([NAMES[m] for m in order], fontsize=8)
    axes[1].set(ylabel="Accuracy per fold", title="Dispersió entre folds (caixa) i mitjana (triangle)"); axes[1].grid(axis="y", alpha=.3)
    fig.suptitle(ttl); fig.tight_layout(); fig.savefig(out / "folds.png", dpi=150); plt.close(fig)

    # ---------------- anàlisi automàtica ----------------
    L = [f"# Anàlisi automàtica · classificadors ({a.feature})", "",
         "_Xifres calculades automàticament; la interpretació va al README (D10)._", "",
         f"- Configuració BoAW: {cfg_label(a.feature, cfg)} ({how}) · d={d} · {len(fd)} folds (els mateixos per a tots els valors).",
         "- Protocol: **validació creuada simple per valor d'hiperparàmetre** (no imbricada). La mitjana del valor triat és "
         "lleugerament optimista; la xifra honesta és la del test (W4).", "",
         "## El millor valor de cada model", "",
         "| Model | Millor valor | Accuracy ± std | mín–màx folds | Macro F1 | Train | Train−val | Default W2 | Δ vs default | Valors indistingibles del millor |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in met.itertuples():
        L.append(f"| {r.model_nom} | {r.params} | {r.val_acc:.3f} ± {r.val_acc_std:.3f} | {r.val_acc_min:.3f}–{r.val_acc_max:.3f} | "
                 f"{r.val_macro_f1:.3f} | {r.train_acc:.3f} | {r.overfit_gap:.3f} | {r.default_val_acc:.3f} ({r.default_W2}) | "
                 f"{r.millora_vs_default_pts:+.1f} pts ({r.veredicte_vs_default}) | {r.n_indistingibles}/{r.n_valors_provats} |")
    L += ["", "## Comparació aparellada entre els millors (mateixos folds)", "",
          "| A | B | Δ A−B (pts) | EE | A guanya | Veredicte |", "|---|---|---|---|---|---|"]
    for r in comp.itertuples():
        L.append(f"| {r.model_a} | {r.model_b} | {r.delta_pts:+.1f} | {r.se_pts:.1f} | {r.a_millor_en} | {r.veredicte} |")
    for m in M:
        gm = g[g.model == m].sort_values("rang_model")
        L += ["", f"## {NAMES[m]}: tots els valors provats", "",
              "| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |", "|---|---|---|---|---|---|---|"]
        for r in gm.itertuples():
            L.append(f"| {r.rang_model} | {r.params}{' (W2)' if r.es_default else ''} | {r.val_acc:.3f} ± {r.val_acc_std:.3f} | "
                     f"{r.val_acc_min:.3f}–{r.val_acc_max:.3f} | {r.train_acc:.3f} | {r.delta_vs_millor_model*100:+.1f} ({r.se_delta*100:.1f}) | {r.veredicte} |")
    L += ["", "Lectura: si molts valors són «indistingibles del millor», la superfície és plana i l'elecció concreta importa poc; "
          "llavors convé el valor més regularitzat/senzill d'entre els indistingibles. Una std entre folds més petita indica un model més estable."]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(met.drop(columns=["model"]).round(3).to_string(index=False))
    print(comp.round(2).to_string(index=False))
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()
