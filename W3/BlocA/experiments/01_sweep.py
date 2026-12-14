"""D8 — Escombrat de la representació BoAW en DUES ETAPES (més ràpid que la graella completa k × finestra).

Abans (graella completa) es provaven totes les combinacions k × n_fft × solapament: 24-28 configuracions × 5 folds,
cadascuna amb un K-Means per fold. Ara:

  ETAPA 1 · k FIXA (K_FIX = 1000 a src/config.py; justificació amb dades reals a justifica_k_fixa.py)
      àudio (mfcc, mel): es proven totes les combinacions de MIDA DE FINESTRA (n_fft) × SOLAPAMENT
      imatge (img)     : es proven totes les combinacions de paràmetres del SIFT DENS (step × size)
      -> rànquing per accuracy de validation; les TOP_N millors passen a l'etapa 2
  ETAPA 2 · k
      per a cadascuna de les TOP_N configuracions de l'etapa 1 es prova k ∈ STAGE2_KS (les files amb k = K_FIX
      es reutilitzen de l'etapa 1, no es recalculen). Es fa per a les tres característiques amb la mateixa graella
      de k, de manera que les corbes es poden comparar directament (gràfica conjunta results/sweep/k_tres_caracteristiques.png).

Per què TOP_N i no només la millor: a l'etapa 1 les diferències entre finestres solen ser d'1-2 punts (dins del soroll
de la validació) i a la graella completa anterior la millor finestra canviava segons k (interacció k × finestra). Passar-ne
unes quantes a l'etapa 2 evita triar una finestra «per sort» amb la k fixa (a GTZAN-MFCC, amb k=500 la millor finestra real quedava última).

SENSE K-FOLD: la calibració de paràmetres (finestra, SIFT, k) es fa amb UNA sola partició train -> validation (la de
results/split.json: train 70% / validation 15%; el test no es toca). El diccionari K-Means s'ajusta només amb els frames
del train i l'accuracy es mesura a validation. Totes les configuracions fan servir la mateixa partició. El soroll
d'aquesta mesura és l'error estàndard binomial, sqrt(p(1-p)/n_val) (≈ 3.7 punts amb 150 pistes de validation a GTZAN):
les diferències més petites que ~2 EE no es poden distingir. El K-fold només es fa servir després, per als
classificadors (03_classifiers.py) i la confiança (02_confidence.py).
El classificador de l'escombrat és fix (Random Forest de 200 arbres) perquè aquí es compara la REPRESENTACIÓ.

Ús (des de l'arrel del repositori):
    python W3/BlocA/experiments/01_sweep.py --feature mfcc --etapa 1          # només finestres (k = K_FIX)
    python W3/BlocA/experiments/01_sweep.py --feature mfcc --etapa 2          # k sobre les 5 millors finestres
    python W3/BlocA/experiments/01_sweep.py --feature mfcc mel img            # etapa 1 + 2 per a les tres i gràfica conjunta
    python W3/BlocA/experiments/01_sweep.py --feature img --steps 8 12 --sizes 16 24   # graella SIFT pròpia
    python W3/BlocA/experiments/01_sweep.py --feature mfcc --plots-only       # refà gràfiques i anàlisi dels CSV
(els CSV es desen progressivament i es REPRENEN: les configuracions ja fetes no es recalculen)

Sortida a W3/BlocA/results/sweep/<feature>/:
  etapa1_<feature>.csv, etapa1_ranking.csv, etapa1_analisi.md, e1_*.png
  etapa2_<feature>.csv, etapa2_ranking.csv, etapa2_analisi.md, e2_*.png
i a W3/BlocA/results/sweep/: k_tres_caracteristiques.png, k_tres_caracteristiques.md
"""
import argparse
import itertools
import sys
import time

import _common
from _common import (CFG_COLS, FEATURES, SIFT_SIZES, SIFT_STEPS, STAGE2_KS, WINDOW_NFFTS, WINDOW_OVERLAPS,
                     K_FIX, TOP_N, sweep_stage_csv)

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import sweep_plots
from src.config import SEED
from src.cv import fold_histograms, score_folds
from src.data import get_data_holdout

KEEP = ["feature", *CFG_COLS, "k", "fold", "val_acc", "val_f1", "train_acc", "n_val", "frames_per_pista", "temps_s"]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", "--features", dest="features", nargs="+", default=["mfcc"], choices=FEATURES)
    p.add_argument("--etapa", choices=["1", "2", "tot"], default="tot")
    p.add_argument("--k-fix", type=int, default=K_FIX, help="k fixa de l'etapa 1")
    p.add_argument("--top", type=int, default=TOP_N, help="configuracions de l'etapa 1 que passen a l'etapa 2")
    p.add_argument("--n_ffts", type=int, nargs="+", default=WINDOW_NFFTS)
    p.add_argument("--overlaps", type=float, nargs="+", default=WINDOW_OVERLAPS)
    p.add_argument("--steps", type=int, nargs="+", default=SIFT_STEPS, help="SIFT dens: distància entre punts (px)")
    p.add_argument("--sizes", type=int, nargs="+", default=SIFT_SIZES, help="SIFT dens: mida del tros (px)")
    p.add_argument("--ks", type=int, nargs="+", default=STAGE2_KS, help="valors de k de l'etapa 2")
    p.add_argument("--plots-only", action="store_true", help="no calcula res; refà gràfiques i anàlisi dels CSV")
    return p.parse_args()


def key(r):
    """Clau d'una configuració + k (per reprendre i per no repetir)."""
    return (int(r["n_fft"]), round(float(r["overlap"]), 2), int(r["sift_step"]), int(r["sift_size"]), int(r["k"]))


def load_rows(csv):
    if not csv.exists():
        return []
    df = pd.read_csv(csv)
    for c in CFG_COLS:
        if c not in df:
            df[c] = 0
    return df.to_dict("records")


def save(rows, csv):
    df = pd.DataFrame(rows)
    df[[c for c in KEEP if c in df]].to_csv(csv, index=False)


def evaluate(feature, cfg, ks, rows, done, csv):
    """Extreu (o llegeix de la memòria cau) les característiques d'una configuració i avalua cada k amb UNA
    partició train -> validation (sense K-fold).
    cfg = dict(n_fft, overlap, sift_step, sift_size)."""
    todo = [k for k in ks if key({**cfg, "k": k}) not in done]
    if not todo:
        return
    tracks, y, _, folds = get_data_holdout(feature, cfg["n_fft"], cfg["overlap"],
                                           sift_step=cfg["sift_step"] or None, sift_size=cfg["sift_size"] or None)
    fpp = float(np.mean([len(t) for t in tracks]))                 # frames (o descriptors SIFT) per pista
    for k in todo:
        t0 = time.time()
        fd = fold_histograms(tracks, y, folds, k)                    # diccionari amb el train, histogrames de train i val
        r = score_folds(fd, lambda: RandomForestClassifier(200, random_state=SEED, n_jobs=-1))[0]
        dt = time.time() - t0
        rows.append(dict(feature=feature, **cfg, k=k, **r, n_val=len(folds[0][1]), frames_per_pista=fpp, temps_s=dt))
        done.add(key({**cfg, "k": k}))
        save(rows, csv)
        se = np.sqrt(r["val_acc"] * (1 - r["val_acc"]) / len(folds[0][1]))
        print(f"{feature} {cfg} k={k:5d} acc(val)={r['val_acc']:.3f} (EE {se:.3f}) "
              f"frames/pista={fpp:.0f} {dt:.1f}s", flush=True)


def stage1_configs(a, feature):
    if feature == "img":            # imatge: paràmetres del SIFT dens (no hi ha finestra)
        return [dict(n_fft=0, overlap=0.0, sift_step=st, sift_size=sz) for st, sz in itertools.product(a.steps, a.sizes)]
    return [dict(n_fft=n, overlap=ov, sift_step=0, sift_size=0) for n, ov in itertools.product(a.n_ffts, a.overlaps)]


def run_stage1(a, feature):
    csv = sweep_stage_csv(feature, 1)
    csv.parent.mkdir(parents=True, exist_ok=True)
    rows = load_rows(csv)
    done = {key(r) for r in rows}
    print(f"\n=== {feature} · ETAPA 1: k fixa = {a.k_fix} · {len(stage1_configs(a, feature))} configuracions ===")
    for cfg in stage1_configs(a, feature):
        evaluate(feature, cfg, [a.k_fix], rows, done, csv)
    return pd.DataFrame(rows)


def top_configs(df1, k_fix, n):
    """Les n millors configuracions de l'etapa 1 (accuracy mitjana amb k = k_fix)."""
    d = df1[df1.k == k_fix]
    g = d.groupby(CFG_COLS).val_acc.mean().sort_values(ascending=False)
    return [dict(zip(CFG_COLS, (int(i[0]), float(i[1]), int(i[2]), int(i[3])))) for i in g.index[:n]]


def run_stage2(a, feature):
    df1 = pd.DataFrame(load_rows(sweep_stage_csv(feature, 1)))
    if df1.empty or not (df1.k == a.k_fix).any():
        sys.exit(f"No hi ha etapa 1 per a '{feature}' amb k={a.k_fix}. Executa primer --etapa 1.")
    tops = top_configs(df1, a.k_fix, a.top)
    csv = sweep_stage_csv(feature, 2)
    rows = load_rows(csv)
    done = {key(r) for r in rows}
    # les files amb k = k_fix ja són a l'etapa 1: es copien (mateixa partició, mateixa llavor => mateix resultat)
    for cfg in tops:
        for r in df1[df1.k == a.k_fix].to_dict("records"):
            if key(r) == key({**cfg, "k": a.k_fix}) and key(r) not in done:
                rows.append(r)
        done.add(key({**cfg, "k": a.k_fix}))
    save(rows, csv)
    print(f"\n=== {feature} · ETAPA 2: k ∈ {a.ks} sobre les {len(tops)} millors configuracions de l'etapa 1 ===")
    for cfg in tops:
        evaluate(feature, cfg, a.ks, rows, done, csv)
    df2 = pd.DataFrame(rows)
    # només les TOP actuals (si s'ha canviat --top o la graella, les antigues queden al CSV però no es mostren)
    keep = {key({**c, "k": 0})[:4] for c in tops}
    return df2[[key(r)[:4] in keep for r in df2.to_dict("records")]]


if __name__ == "__main__":
    a = parse()
    stages = ["1", "2"] if a.etapa == "tot" else [a.etapa]
    for f in a.features:
        for st in stages:
            if a.plots_only:
                rows = load_rows(sweep_stage_csv(f, int(st)))
                if not rows:
                    print(f"[AVÍS] No hi ha etapa{st}_{f}.csv: no es fan gràfiques d'aquesta etapa.")
                    continue
                df = pd.DataFrame(rows)
            else:
                df = run_stage1(a, f) if st == "1" else run_stage2(a, f)
            if st == "1":
                sweep_plots.make_stage1(df, f, a.k_fix, a.top)
            else:
                sweep_plots.make_stage2(df, f, a.k_fix)
    if "2" in stages:
        sweep_plots.make_k_all()               # corbes de k de totes les característiques que ja tenen etapa 2
