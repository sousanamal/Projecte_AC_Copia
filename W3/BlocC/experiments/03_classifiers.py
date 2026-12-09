"""D9/D10 — Els 3 millors classificadors de W2 (Regressió logística, Random Forest, SVM-RBF), AJUSTATS amb K-fold.

Sobre els MATEIXOS histogrames BoAW (diccionari reajustat dins de cada fold):
  * variant «default»: hiperparàmetres de W2
  * variant «ajustat»: millor combinació d'una graella d'hiperparàmetres, triada amb un K-fold INTERIOR
    de 3 folds dins del train de cada fold exterior (K-fold imbricat / nested). Així l'accuracy «ajustat»
    es mesura en pistes que la cerca d'hiperparàmetres no ha vist: no és optimista per la cerca.
  kNN i Gaussian NB es descarten (clarament pitjors a W2).

Graelles (comentades a make_models):
  Random Forest         : max_features, min_samples_leaf, max_depth
  Regressió logística   : C (força de la regularització; més petit = més regularització)
  SVM-RBF               : C i gamma. gamma = f/d (d = dimensió de l'histograma = k): a W2 la graella
                          de gamma era absoluta (0.01…1) i amb k=500 el valor 'scale'≈0.002 era més petit que
                          tots: mai es va explorar per sota.

Al final s'ajusta cada model amb tot train+validation (K-fold de 5) per desar `best_hyperparams.json`
(per al Bloc B i W4). Aquesta accuracy de CV és optimista: només serveix per TRIAR; el test no es toca.

Ús:
    python W3/BlocA/experiments/03_classifiers.py --feature mfcc     # usa la millor configuració de l'escombrat
    python W3/BlocA/experiments/03_classifiers.py --feature mfcc --quick

Sortida a W3/BlocA/results/classifiers/<feature>/:
  metriques.csv, metriques_per_classe.csv, hiperparametres_per_fold.json, best_hyperparams.json, config.json,
  comparacio.png, matriu_<model>.png i matriu_<model>.csv (out-of-fold, variant ajustada)
"""
import argparse
from collections import Counter

import _common
from _common import out_dir, paired, resolve_config, save_json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.boaw import fit_dictionary, histograms
from src.config import SEED
from src.cv import fold_histograms
from src.data import get_data, take, trainval_index
from src.cleaning import get_valid_files
from src.evaluation import plot_confusion

NAMES = {"random_forest": "Random Forest", "logreg": "Regressió logística", "svm": "SVM-RBF"}


def make_models(d, quick):
    """Per a cada model: com es construeix el «default» de W2 i el model + graella de la versió «ajustada».
    d = dimensió de l'histograma (= k)."""
    f = [0.3, 1, 3] if quick else [0.1, 0.3, 1, 3, 10]          # factors de gamma: gamma = f / d
    return {
        "random_forest": dict(
            default=lambda: RandomForestClassifier(200, random_state=SEED, n_jobs=-1),
            base=lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=1),
            grid={"max_features": ["sqrt", 0.1] if quick else ["sqrt", 0.1, 0.3],   # variables per divisió
                  "min_samples_leaf": [1, 3],                                         # més gran = més regularitzat
                  "max_depth": [None, 20]}),
        "logreg": dict(
            default=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            base=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
            grid={"logisticregression__C": [0.01, 0.1, 1] if quick else [0.001, 0.01, 0.1, 1, 10]}),
        "svm": dict(
            default=lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
            base=lambda: make_pipeline(StandardScaler(), SVC(probability=False)),
            grid={"svc__C": [10, 100] if quick else [1, 10, 100, 1000],
                  "svc__gamma": [x / d for x in f]}),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=["mfcc", "mel", "img"])
    p.add_argument("--n_fft", type=int, default=None)
    p.add_argument("--overlap", type=float, default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--inner", type=int, default=3, help="folds de la cerca interior")
    p.add_argument("--quick", action="store_true", help="graelles petites")
    a = p.parse_args()
    cfg, how = resolve_config(a.feature, a.n_fft, a.overlap, a.k)
    out = out_dir("classifiers", a.feature)

    tracks, y, genres, folds = get_data(a.feature, cfg["n_fft"], cfg["overlap"])
    fd = fold_histograms(tracks, y, folds, cfg["k"])                 # diccionari per fold
    d = fd[0]["Htr"].shape[1]
    M = make_models(d, a.quick)
    inner = StratifiedKFold(a.inner, shuffle=True, random_state=SEED)

    rows, params = [], {m: [] for m in M}
    oof_pred = {m: [] for m in M}; oof_true = []                     # prediccions out-of-fold (variant ajustada)
    for f in fd:
        oof_true.append(f["yva"])
        for m, s in M.items():
            # (1) default de W2
            clf = s["default"]().fit(f["Htr"], f["ytr"]); pr = clf.predict(f["Hva"])
            rows.append(dict(model=m, variant="default", fold=f["fold"], val_acc=accuracy_score(f["yva"], pr),
                             val_macro_f1=f1_score(f["yva"], pr, average="macro"), train_acc=clf.score(f["Htr"], f["ytr"])))
            # (2) ajustat: GridSearchCV (cerca interior) i avaluació al fold de validació
            gs = GridSearchCV(s["base"](), s["grid"], cv=inner, scoring="accuracy", n_jobs=-1).fit(f["Htr"], f["ytr"])
            pr = gs.predict(f["Hva"]); oof_pred[m].append(pr)
            rows.append(dict(model=m, variant="ajustat", fold=f["fold"], val_acc=accuracy_score(f["yva"], pr),
                             val_macro_f1=f1_score(f["yva"], pr, average="macro"), train_acc=gs.score(f["Htr"], f["ytr"])))
            params[m].append(gs.best_params_)
            print(f"fold {f['fold']} {m:14s} default={rows[-2]['val_acc']:.3f} ajustat={rows[-1]['val_acc']:.3f} {gs.best_params_}", flush=True)
    df = pd.DataFrame(rows)

    # --- resum: mitjana ± std entre folds + diferència aparellada ajustat − default ---
    g = (df.groupby(["model", "variant"]).agg(val_acc=("val_acc", "mean"), val_acc_std=("val_acc", "std"),
                                              val_macro_f1=("val_macro_f1", "mean"), train_acc=("train_acc", "mean"))
         .reset_index())
    g["overfit_gap"] = g.train_acc - g.val_acc
    g["key"] = g.model
    g["model_nom"] = [f"{NAMES[m]} ({v})" for m, v in zip(g.model, g.variant)]
    imp = {m: paired(df[(df.model == m) & (df.variant == "ajustat")].val_acc,
                     df[(df.model == m) & (df.variant == "default")].val_acc) for m in M}
    g["millora_vs_default_pts"] = [imp[m]["mean"] * 100 if v == "ajustat" else np.nan for m, v in zip(g.model, g.variant)]
    g["veredicte"] = [imp[m]["verdict"] if v == "ajustat" else "" for m, v in zip(g.model, g.variant)]
    g.sort_values("val_acc", ascending=False).round(4).to_csv(out / "metriques.csv", index=False)
    df.round(4).to_csv(out / "resultats_folds.csv", index=False)
    save_json(out / "hiperparametres_per_fold.json", {m: [dict(p_) for p_ in v] for m, v in params.items()})

    # --- mètriques per classe i matrius de confusió (out-of-fold, variant ajustada) ---
    yt = np.concatenate(oof_true); per_class = []
    for m in M:
        pv = np.concatenate(oof_pred[m])
        pr_, rc_, f1_, sup = precision_recall_fscore_support(yt, pv, labels=range(len(genres)), zero_division=0)
        per_class += [dict(model=NAMES[m] + " (ajustat)", genere=genres[i], precision=pr_[i], recall=rc_[i], f1=f1_[i], suport=sup[i])
                      for i in range(len(genres))]
        pd.DataFrame(confusion_matrix(yt, pv, labels=range(len(genres))), index=genres, columns=genres).to_csv(out / f"matriu_{m}.csv")
        plot_confusion(yt, pv, genres, out / f"matriu_{m}.png",
                       f"{NAMES[m]} (ajustat) · {a.feature}\nout-of-fold acc={accuracy_score(yt, pv):.3f}")
    pd.DataFrame(per_class).round(4).to_csv(out / "metriques_per_classe.csv", index=False)

    # --- ajust final amb tot train+validation: hiperparàmetres per a B / W4 (accuracy CV OPTIMISTA) ---
    files, _, _ = get_valid_files(); tv = trainval_index(files, y)
    Hall = histograms(take(tracks, tv), fit_dictionary(take(tracks, tv), cfg["k"], SEED)); yall = y[tv]
    final = {}
    for m, s in M.items():
        gs = GridSearchCV(s["base"](), s["grid"], cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          scoring="accuracy", n_jobs=-1).fit(Hall, yall)
        final[m] = dict(params=gs.best_params_, cv_acc_optimista=float(gs.best_score_))
    save_json(out / "best_hyperparams.json", dict(config=cfg, origen_configuracio=how, d=d, models=final))
    save_json(out / "config.json", dict(feature=a.feature, **cfg, origen_configuracio=how, folds_exteriors=len(fd),
                                        folds_interiors=a.inner, preprocessament_comu="StandardScaler + K-Means ajustats només amb frames de train de cada fold -> histograma BoAW",
                                        nota="K-fold imbricat: l'accuracy 'ajustat' no és optimista per la cerca d'hiperparàmetres"))

    # --- gràfica: default vs ajustat per model (barres = mitjana K-fold, línia = std entre folds, ◆ = train) ---
    fig, ax = plt.subplots(figsize=(8.5, 5)); w = 0.36
    for i, (v, c) in enumerate([("default", "tab:gray"), ("ajustat", "tab:blue")]):
        s = g[g.variant == v].set_index("model").loc[list(M)]
        xs = np.arange(len(M)) + (i - .5) * w
        ax.bar(xs, s.val_acc, w, yerr=s.val_acc_std, capsize=3, label=v, color=c)
        ax.scatter(xs, s.train_acc, marker="D", color="k", zorder=3, label="accuracy train" if i == 0 else None)
        for x, val in zip(xs, s.val_acc):
            ax.text(x, val + .015, f"{val:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(M))); ax.set_xticklabels([NAMES[m] for m in M]); ax.set_ylim(0, 1.05)
    ax.axhline(0.10, color="gray", ls=":")
    ax.set(ylabel="Accuracy (K-fold)", title=f"Classificadors · {a.feature} · k={cfg['k']}" + ("" if a.feature == "img" else f", n_fft={cfg['n_fft']}, ov={cfg['overlap']:.0%}"))
    ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "comparacio.png", dpi=150); plt.close(fig)

    # --- anàlisi automàtica ---
    L = [f"# Anàlisi automàtica · classificadors ({a.feature})", "",
         "_Xifres calculades automàticament; la interpretació va al README (D10)._", "",
         f"- Configuració: {cfg} ({how}) · d={d} · folds exteriors={len(fd)} · cerca interior={a.inner} folds (imbricat)", "",
         "| Model | Variant | Accuracy (± std folds) | Macro F1 | Train | Train−val |", "|---|---|---|---|---|---|"]
    for r in g.sort_values("val_acc", ascending=False).itertuples():
        L.append(f"| {NAMES[r.model]} | {r.variant} | {r.val_acc:.3f} ± {r.val_acc_std:.3f} | {r.val_macro_f1:.3f} | {r.train_acc:.3f} | {r.overfit_gap:.3f} |")
    L += ["", "## Millora de l'ajust (ajustat − default, aparellat per folds)", "", "| Model | Δ (pts) | EE | ajustat millor en | veredicte |", "|---|---|---|---|---|"]
    for m in M:
        q = imp[m]; L.append(f"| {NAMES[m]} | {q['mean']*100:+.1f} | {q['se']*100:.1f} | {q['wins']}/{q['n']} folds | {q['verdict']} |")
    L += ["", "## Hiperparàmetres triats a cada fold (cerca interior)", ""]
    for m in M:
        L.append(f"**{NAMES[m]}**")
        for k_, n in Counter(str(sorted(p_.items())) for p_ in params[m]).most_common():
            L.append(f"- {n}/{len(fd)} folds: `{k_}`")
        L.append("")
    L += ["## Ajust final amb tot train+validation (accuracy de CV OPTIMISTA, només per triar)", ""]
    L += [f"- {NAMES[m]}: `{v['params']}` · CV={v['cv_acc_optimista']:.3f}" for m, v in final.items()]
    L += ["", "Si els hiperparàmetres canvien molt entre folds, la superfície és plana i el «millor» és inestable. Cap model s'avalua al test."]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(g.sort_values("val_acc", ascending=False).drop(columns=["key", "model_nom"]).round(3).to_string(index=False))
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()
