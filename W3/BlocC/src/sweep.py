"""Escombrat de la representació BoAW en DUES ETAPES i SENSE K-FOLD (mateix protocol que W3/BlocA/experiments/01_sweep.py).

  ETAPA 1 · k FIXA (K_FIX)  : totes les combinacions de mida de finestra (n_fft) × solapament
  ETAPA 2 · k               : les TOP_N millors finestres de l'etapa 1 × k ∈ STAGE2_KS (les de k = K_FIX es reutilitzen)

Cada configuració: diccionari K-Means i Random Forest (200 arbres) entrenats amb el TRAIN de la partició i accuracy
mesurada a VALIDATION (una sola partició; el test no es toca). Es fa per a cada estratègia de partició:
  artist -> split per artista (results/split.json)      random -> split aleatori estratificat
Sortides: results/sweep/<estratègia>/<feature>/etapa{1,2}_<feature>.csv, *_ranking.csv, *_analisi.md, e1_*.png, e2_*.png
"""
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from . import sweep_plots
from .config import K_FIX, SEED, STAGE2_KS, TOP_N, WINDOW_NFFTS, WINDOW_OVERLAPS
from .cv import fold_histograms, score_folds
from .data import get_tracks, holdout

CFG_COLS = sweep_plots.CFG_COLS
KEEP = ["feature", "strategy", *CFG_COLS, "k", "fold", "val_acc", "val_f1", "train_acc", "n_val", "frames_per_pista", "temps_s"]


def _key(r):
    return (int(r["n_fft"]), round(float(r["overlap"]), 2), int(r["k"]))


def _load(csv):
    return pd.read_csv(csv).to_dict("records") if csv.exists() else []


def _save(rows, csv):
    df = pd.DataFrame(rows)
    df[[c for c in KEEP if c in df]].to_csv(csv, index=False)


def _evaluate(feature, strategy, cfg, ks, rows, done, csv):
    todo = [k for k in ks if _key({**cfg, "k": k}) not in done]
    if not todo:
        return
    tracks, y, _, files = get_tracks(feature, cfg["n_fft"], cfg["overlap"])
    split = holdout(files, y, strategy)                       # [(train, val)]: SENSE K-fold
    fpp = float(np.mean([len(t) for t in tracks]))
    for k in todo:
        t0 = time.time()
        fd = fold_histograms(tracks, y, split, k)              # diccionari amb el train; histogrames de train i val
        r = score_folds(fd, lambda: RandomForestClassifier(200, random_state=SEED, n_jobs=-1))[0]
        rows.append(dict(feature=feature, strategy=strategy, **cfg, k=k, **r, n_val=len(split[0][1]),
                         frames_per_pista=fpp, temps_s=time.time() - t0))
        done.add(_key({**cfg, "k": k}))
        _save(rows, csv)
        print(f"[SWEEP {strategy} {feature}] fft={cfg['n_fft']:4d} ov={cfg['overlap']:.2f} k={k:4d} -> acc(val)={r['val_acc']:.3f}", flush=True)


def run_stage1(feature, strategy, k_fix=K_FIX, n_ffts=WINDOW_NFFTS, overlaps=WINDOW_OVERLAPS, top=TOP_N):
    sweep_plots.set_strategy(strategy)
    csv = sweep_plots.sweep_stage_csv(feature, 1)
    csv.parent.mkdir(parents=True, exist_ok=True)
    rows = _load(csv)
    done = {_key(r) for r in rows}
    for n, ov in itertools.product(n_ffts, overlaps):
        _evaluate(feature, strategy, dict(n_fft=n, overlap=ov, sift_step=0, sift_size=0), [k_fix], rows, done, csv)
    df = pd.DataFrame(rows)
    sweep_plots.make_stage1(df, feature, k_fix, top)
    return df


def run_stage2(feature, strategy, k_fix=K_FIX, ks=STAGE2_KS, top=TOP_N):
    sweep_plots.set_strategy(strategy)
    df1 = pd.DataFrame(_load(sweep_plots.sweep_stage_csv(feature, 1)))
    d = df1[df1.k == k_fix]
    if d.empty:
        raise SystemExit(f"No hi ha etapa 1 ({strategy}, {feature}) amb k={k_fix}.")
    best = d.groupby(["n_fft", "overlap"]).val_acc.mean().sort_values(ascending=False).index[:top]
    tops = [dict(n_fft=int(n), overlap=float(o), sift_step=0, sift_size=0) for n, o in best]
    csv = sweep_plots.sweep_stage_csv(feature, 2)
    rows = _load(csv)
    done = {_key(r) for r in rows}
    for c in tops:                                                 # k = k_fix: es reutilitza l'etapa 1
        kk = _key({**c, "k": k_fix})
        if kk not in done:
            rows += [r for r in d.to_dict("records") if _key(r) == kk]
            done.add(kk)
    _save(rows, csv)
    for c in tops:
        _evaluate(feature, strategy, c, ks, rows, done, csv)
    df2 = pd.DataFrame(rows)
    keep = {(c["n_fft"], round(c["overlap"], 2)) for c in tops}
    df2 = df2[[(int(r.n_fft), round(float(r.overlap), 2)) in keep for r in df2.itertuples()]]
    sweep_plots.make_stage2(df2, feature, k_fix)
    return df2


def plots_only(feature, strategy, k_fix=K_FIX, top=TOP_N):
    sweep_plots.set_strategy(strategy)
    for st in (1, 2):
        rows = _load(sweep_plots.sweep_stage_csv(feature, st))
        if rows:
            (sweep_plots.make_stage1(pd.DataFrame(rows), feature, k_fix, top) if st == 1
             else sweep_plots.make_stage2(pd.DataFrame(rows), feature, k_fix))
