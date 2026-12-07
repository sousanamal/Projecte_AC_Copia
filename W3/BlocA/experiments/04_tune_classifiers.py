"""A4 — Ajust d'hiperparàmetres dels 3 millors classificadors de W2 amb K-FOLD IMBRICAT (nested CV).

  * Regressió logística · Random Forest · SVM-RBF  (kNN i Gaussian NB descartats a W2)
  * Bucle exterior: els mateixos K folds que a A2 → l'estimació és de dades no vistes pel cerca.
  * Bucle interior: GridSearchCV de 3 folds sobre el train de cada fold exterior → l'estimació NO és optimista.
  * «default» = hiperparàmetres de W2; «tuned» = millor de la graella (triat dins de cada fold).
  * Extres de la graella: transformació Hellinger (arrel quadrada de l'histograma) abans de l'escalat;
    gamma de l'SVM en múltiples de 1/d (a W2 la graella era absoluta i mai va explorar valors per sota de 'scale').
  * Al final, un ajust sobre TOT train+validation (K-fold de 5) dona `best_hyperparams.json` per a W3-B/C.

Ús:
    python W3/BlocA/experiments/04_tune_classifiers.py                  # configuració = millor d'A2
    python W3/BlocA/experiments/04_tune_classifiers.py --n_fft 512 --overlap 0.5 --k 500
    python W3/BlocA/experiments/04_tune_classifiers.py --quick

Sortida a W3/BlocA/results/A4_classificadors/: resultats_folds.csv, resum.csv, hiperparametres_per_fold.json,
best_hyperparams.json, comparacio.png, analisi.md
"""
import argparse
import json
from collections import Counter

import _common
from _common import out_dir, paired, save_json, summarize, fmt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from src.boaw import fit_dictionary, histograms
from src.config import RESULTS_DIR, SEED
from src.cv import fold_histograms
from src.data import get_data, take

NAMES = {"random_forest": "Random Forest", "logreg": "Regressió logística", "svm": "SVM-RBF"}


def pre_std():
    return StandardScaler()


def pre_hel():
    return make_pipeline(FunctionTransformer(np.sqrt), StandardScaler())


def specs(d, quick):
    f = [0.3, 1, 3] if quick else [0.1, 0.3, 1, 3, 10]
    return {
        "random_forest": dict(
            default=lambda: RandomForestClassifier(200, random_state=SEED, n_jobs=-1),
            pipe=lambda: RandomForestClassifier(random_state=SEED, n_jobs=1),
            grid={"n_estimators": [300], "max_features": ["sqrt", 0.1, 0.3] if not quick else ["sqrt", 0.1],
                  "min_samples_leaf": [1, 3], "max_depth": [None, 20]}),
        "logreg": dict(
            default=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            pipe=lambda: Pipeline([("pre", pre_std()), ("clf", LogisticRegression(max_iter=5000))]),
            grid={"pre": [pre_std(), pre_hel()], "clf__C": [0.001, 0.01, 0.1, 1, 10] if not quick else [0.01, 0.1, 1]}),
        "svm": dict(
            default=lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
            pipe=lambda: Pipeline([("pre", pre_std()), ("clf", SVC())]),
            grid={"pre": [pre_std(), pre_hel()], "clf__C": [1, 10, 100, 1000] if not quick else [10, 100],
                  "clf__gamma": [x / d for x in f]}),
    }


def clean_params(p):
    out = {}
    for k, v in p.items():
        out[k] = ("hellinger+std" if isinstance(v, Pipeline) else "std") if k == "pre" else v
    return out


def pick_config(a):
    if a.n_fft is not None and a.overlap is not None and a.k is not None:
        return dict(n_fft=a.n_fft, overlap=a.overlap, k=a.k), "manual"
    p = RESULTS_DIR / "A2_finestra" / "mfcc" / "best_config.json"
    if p.exists():
        b = json.loads(p.read_text())
        return dict(n_fft=b["n_fft"], overlap=b["overlap"], k=b["k"]), "millor de l'escombrat A2 (K-fold)"
    print("[AVÍS] no hi ha A2/best_config.json: s'usa la millor de W2 (n_fft=512, 50%, k=500)")
    return dict(n_fft=512, overlap=0.5, k=500), "millor de W2 (per defecte)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_fft", type=int); p.add_argument("--overlap", type=float); p.add_argument("--k", type=int)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--inner", type=int, default=3)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    cfg, how = pick_config(a)
    out = out_dir("A4_classificadors")
    print("Configuració:", cfg, "·", how)

    D = get_data("mfcc", cfg["n_fft"], cfg["overlap"], a.folds)
    fd = fold_histograms(D["tracks"], D["y"], D["folds"], cfg["k"])
    d = fd[0]["Htr"].shape[1]
    S = specs(d, a.quick)
    inner = StratifiedKFold(a.inner, shuffle=True, random_state=SEED)

    rows, params = [], {m: [] for m in S}
    for f in fd:
        for m, s in S.items():
            clf = s["default"]().fit(f["Htr"], f["ytr"]); pr = clf.predict(f["Hva"])
            rows.append(dict(model=m, variant="default", fold=f["fold"], acc=accuracy_score(f["yva"], pr),
                             f1=f1_score(f["yva"], pr, average="macro"), train_acc=clf.score(f["Htr"], f["ytr"])))
            gs = GridSearchCV(s["pipe"](), s["grid"], cv=inner, scoring="accuracy", n_jobs=-1).fit(f["Htr"], f["ytr"])
            pr = gs.predict(f["Hva"])
            rows.append(dict(model=m, variant="tuned", fold=f["fold"], acc=accuracy_score(f["yva"], pr),
                             f1=f1_score(f["yva"], pr, average="macro"), train_acc=gs.score(f["Htr"], f["ytr"])))
            params[m].append(clean_params(gs.best_params_))
            print(f"fold {f['fold']} {m:14s} default={rows[-2]['acc']:.3f} tuned={rows[-1]['acc']:.3f} {params[m][-1]}", flush=True)
        pd.DataFrame(rows).to_csv(out / "resultats_folds.csv", index=False)
    df = pd.DataFrame(rows)
    df["cfg"] = df.model + "|" + df.variant
    g = summarize(df, ["model", "variant"])
    tr = df.groupby(["model", "variant"]).train_acc.mean().reset_index()
    g = g.merge(tr, on=["model", "variant"])
    g["overfit_gap"] = g.train_acc - g.acc
    g.round(4).to_csv(out / "resum.csv", index=False)
    save_json(out / "hiperparametres_per_fold.json", params)

    # ajust final sobre tot train+validation (selecció, NO avaluació: el test queda intacte)
    tv = D["tv"]
    model = fit_dictionary(take(D["tracks"], tv), cfg["k"], SEED)
    Hall = histograms(take(D["tracks"], tv), model); yall = D["y"][tv]
    final = {}
    for m, s in S.items():
        gs = GridSearchCV(s["pipe"](), s["grid"], cv=StratifiedKFold(a.folds, shuffle=True, random_state=SEED),
                          scoring="accuracy", n_jobs=-1).fit(Hall, yall)
        final[m] = dict(params=clean_params(gs.best_params_), cv_acc_optimista=float(gs.best_score_))
    save_json(out / "best_hyperparams.json", dict(config=cfg, origen_configuracio=how, d=d, models=final))

    # gràfica
    fig, ax = plt.subplots(figsize=(8, 4.8)); w = 0.36
    for i, (v, c) in enumerate([("default", "tab:gray"), ("tuned", "tab:blue")]):
        s = g[g.variant == v].set_index("model").loc[list(S)]
        ax.bar(np.arange(len(S)) + (i - .5) * w, s.acc, w, yerr=s.acc_std, capsize=3, label=v, color=c)
        for x, val in zip(np.arange(len(S)) + (i - .5) * w, s.acc):
            ax.text(x, val + .015, f"{val:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(S))); ax.set_xticklabels([NAMES[m] for m in S]); ax.set_ylim(0, 1)
    ax.set(ylabel="Accuracy (K-fold imbricat, ± std folds)", title=f"A4 · default vs ajustat · n_fft={cfg['n_fft']}, ov={cfg['overlap']:.0%}, k={cfg['k']}")
    ax.grid(axis="y", alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(out / "comparacio.png", dpi=150); plt.close(fig)

    # anàlisi
    L = ["# Anàlisi automàtica A4 · classificadors", "",
         "_Xifres calculades automàticament; la interpretació va al README del Bloc A (D10)._", "",
         f"- Configuració: n_fft={cfg['n_fft']}, solapament {cfg['overlap']:.0%}, k={cfg['k']} ({how}) · dimensió de l'histograma d={d}",
         f"- K-fold exterior = {a.folds} · cerca interior = {a.inner} folds (imbricat: l'accuracy «tuned» no és optimista per la cerca)", "",
         "| Model | Variant | Accuracy (± std folds) | Macro F1 | Accuracy train | Diferència train−val |", "|---|---|---|---|---|---|"]
    for r in g.sort_values("acc", ascending=False).itertuples():
        L.append(f"| {NAMES[r.model]} | {r.variant} | {fmt(r.acc, r.acc_std)} | {r.f1:.3f} | {r.train_acc:.3f} | {r.overfit_gap:.3f} |")
    L += ["", "## Millora de l'ajust (tuned − default, aparellat per folds)", "", "| Model | Δ (pts) | EE | tuned millor en | veredicte |", "|---|---|---|---|---|"]
    for m in S:
        q = paired(df[df.model == m], "variant", "tuned", "default")
        L.append(f"| {NAMES[m]} | {q['mean']*100:+.1f} | {q['se']*100:.1f} | {q['wins']}/{q['n']} folds | {q['verdict']} |")
    L += ["", "## Comparació entre models ajustats (aparellada)", "", "| A − B | Δ (pts) | EE | A millor en | veredicte |", "|---|---|---|---|---|"]
    ms = list(S)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            q = paired(df[df.variant == "tuned"], "model", ms[i], ms[j])
            L.append(f"| {NAMES[ms[i]]} − {NAMES[ms[j]]} | {q['mean']*100:+.1f} | {q['se']*100:.1f} | {q['wins']}/{q['n']} | {q['verdict']} |")
    L += ["", "## Hiperparàmetres triats a cada fold (cerca interior)", ""]
    for m in S:
        c = Counter(json.dumps(p_, sort_keys=True) for p_ in params[m])
        L.append(f"**{NAMES[m]}**")
        for k_, n in c.most_common():
            L.append(f"- {n}/{a.folds} folds: `{k_}`")
        L.append("")
    L += ["## Ajust final sobre tot train+validation (K-fold de 5; accuracy OPTIMISTA, només per triar)", ""]
    for m, v in final.items():
        L.append(f"- {NAMES[m]}: `{json.dumps(v['params'])}` · CV={v['cv_acc_optimista']:.3f}")
    L += ["", "## Precaucions", "",
          "- Si els hiperparàmetres triats canvien molt entre folds, la superfície és plana: el «millor» és inestable.",
          "- Un gap train−val gran (≈0.25-0.30 a W2) indica sobreajust; mireu si l'ajust l'ha reduït.",
          "- Cap classificador s'avalua al test."]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:14]))
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()
