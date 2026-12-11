"""Escombrat d'hiperparàmetres BoAW (n_fft, overlap, k) i classificadors amb K-fold sobre el dataset reduït (300 pistes)."""
import argparse
import itertools
import sys
from pathlib import Path

BLOC_DIR = Path(__file__).resolve().parents[1]
if str(BLOC_DIR) not in sys.path:
    sys.path.insert(0, str(BLOC_DIR))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.boaw import fit_dictionary, histograms
from src.cleaning import get_valid_files
from src.config import DEFAULT_KS, FEATURES, SEED, out_dir, save_json
from src.cv import fold_histograms, score_folds
from src.data import get_data, take, trainval_index
from src.evaluation import paired_fold_diff
from src.models import MODEL_NAMES, make_model_grids
from src.pipeline import resolve_config, sweep_csv
from src.plots import make_sweep_report, plot_confusion


def run_sweep_feature(feature, ks, n_ffts, overlaps, folds_n):
    csv = sweep_csv(feature)
    csv.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(int(r["n_fft"]), round(float(r["overlap"]), 2), int(r["k"])) for r in rows}

    for n_fft, ov in itertools.product(n_ffts, overlaps):
        todo = [k for k in ks if (n_fft, round(ov, 2), k) not in done]
        if not todo:
            continue
        tracks, y, _, folds = get_data(feature, n_fft, ov, folds_n)
        for k in todo:
            fd = fold_histograms(tracks, y, folds, k)
            for r in score_folds(fd, lambda: RandomForestClassifier(200, random_state=SEED, n_jobs=-1)):
                rows.append(dict(feature=feature, n_fft=n_fft, overlap=ov, k=k, **r))
            pd.DataFrame(rows)[["feature", "n_fft", "overlap", "k", "fold", "val_acc", "val_f1"]].to_csv(csv, index=False)
            last = [r["val_acc"] for r in rows[-folds_n:]]
            print(f"[SWEEP {feature}] fft={n_fft:4d} ov={ov:.2f} k={k:4d} -> acc={sum(last)/len(last):.3f}", flush=True)
    df = pd.DataFrame(rows)
    make_sweep_report(df, feature)
    return df


def run_classifiers_feature(feature, inner_folds=3, quick=False):
    cfg, how = resolve_config(feature)
    out = out_dir("classifiers", feature)
    tracks, y, genres, folds = get_data(feature, cfg["n_fft"], cfg["overlap"])
    fd = fold_histograms(tracks, y, folds, cfg["k"])
    d = fd[0]["Htr"].shape[1]
    M = make_model_grids(d, quick=quick, seed=SEED)
    inner = StratifiedKFold(inner_folds, shuffle=True, random_state=SEED)

    rows, params = [], {m: [] for m in M}
    oof_pred = {m: [] for m in M}
    oof_true = []

    for f in fd:
        oof_true.append(f["yva"])
        for m, s in M.items():
            clf = s["default"]().fit(f["Htr"], f["ytr"])
            pr = clf.predict(f["Hva"])
            rows.append(dict(
                model=m, variant="default", fold=f["fold"],
                val_acc=accuracy_score(f["yva"], pr),
                val_macro_f1=f1_score(f["yva"], pr, average="macro"),
                train_acc=clf.score(f["Htr"], f["ytr"]),
            ))

            gs = GridSearchCV(s["base"](), s["grid"], cv=inner, scoring="accuracy", n_jobs=-1).fit(f["Htr"], f["ytr"])
            pr_adj = gs.predict(f["Hva"])
            oof_pred[m].append(pr_adj)
            rows.append(dict(
                model=m, variant="ajustat", fold=f["fold"],
                val_acc=accuracy_score(f["yva"], pr_adj),
                val_macro_f1=f1_score(f["yva"], pr_adj, average="macro"),
                train_acc=gs.score(f["Htr"], f["ytr"]),
            ))
            params[m].append(gs.best_params_)
            print(f"[CLF {feature} fold {f['fold']}] {m:13s} def={rows[-2]['val_acc']:.3f} adj={rows[-1]['val_acc']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    g = (
        df.groupby(["model", "variant"])
        .agg(val_acc=("val_acc", "mean"), val_acc_std=("val_acc", "std"),
             val_macro_f1=("val_macro_f1", "mean"), train_acc=("train_acc", "mean"))
        .reset_index()
    )
    g["overfit_gap"] = g.train_acc - g.val_acc
    imp = {
        m: paired_fold_diff(
            df[(df.model == m) & (df.variant == "ajustat")].val_acc,
            df[(df.model == m) & (df.variant == "default")].val_acc,
        )
        for m in M
    }
    g["millora_vs_default_pts"] = [imp[m]["mean"] * 100 if v == "ajustat" else np.nan for m, v in zip(g.model, g.variant)]
    g["veredicte"] = [imp[m]["verdict"] if v == "ajustat" else "" for m, v in zip(g.model, g.variant)]
    g.sort_values("val_acc", ascending=False).round(4).to_csv(out / "metriques.csv", index=False)
    save_json(out / "hiperparametres_per_fold.json", params)

    yt = np.concatenate(oof_true)
    per_class = []
    for m in M:
        pv = np.concatenate(oof_pred[m])
        pr_, rc_, f1_, sup = precision_recall_fscore_support(yt, pv, labels=range(len(genres)), zero_division=0)
        per_class += [
            dict(model=MODEL_NAMES[m] + " (ajustat)", genere=genres[i], precision=pr_[i], recall=rc_[i], f1=f1_[i], suport=sup[i])
            for i in range(len(genres))
        ]
        pd.DataFrame(confusion_matrix(yt, pv, labels=range(len(genres))), index=genres, columns=genres).to_csv(out / f"matriu_{m}.csv")
        plot_confusion(yt, pv, genres, out / f"matriu_{m}.png", f"{MODEL_NAMES[m]} (ajustat) · {feature}\nout-of-fold acc={accuracy_score(yt, pv):.3f}")
    pd.DataFrame(per_class).round(4).to_csv(out / "metriques_per_classe.csv", index=False)

    files, _, _ = get_valid_files()
    tv = trainval_index(files, y)
    Hall = histograms(take(tracks, tv), fit_dictionary(take(tracks, tv), cfg["k"], SEED))
    yall = y[tv]
    final = {}
    for m, s in M.items():
        gs = GridSearchCV(s["base"](), s["grid"], cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="accuracy", n_jobs=-1).fit(Hall, yall)
        final[m] = dict(params=gs.best_params_, cv_acc_optimista=float(gs.best_score_))
    save_json(out / "best_hyperparams.json", dict(config=cfg, origen_configuracio=how, d=d, models=final))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", nargs="+", default=list(FEATURES), choices=list(FEATURES))
    p.add_argument("--skip-sweep", action="store_true", help="salta l'escombrat i usa la configuració existent")
    p.add_argument("--quick", action="store_true", help="graelles reduïdes")
    a = p.parse_args()

    for f in a.features:
        if not a.skip_sweep:
            ks = [100, 300] if a.quick else DEFAULT_KS[f]
            n_ffts = [512, 1024] if a.quick else [256, 512, 1024]
            overlaps = [0.5] if a.quick else [0.5, 0.75]
            folds_n = 3 if a.quick else 5
            run_sweep_feature(f, ks, n_ffts, overlaps, folds_n)
        run_classifiers_feature(f, inner_folds=2 if a.quick else 3, quick=a.quick)


if __name__ == "__main__":
    main()
