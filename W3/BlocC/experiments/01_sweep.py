"""D7/D8 — Escombrat de k (mida del vocabulari) i de la finestra (n_fft, solapament) amb K-FOLD.

Mateix experiment que a W2, amb aquests canvis:
  * K-fold (5) sobre train+validation en lloc d'una sola validació (el diccionari es reajusta a cada fold)
  * graella REDUÏDA i desplaçada cap on W2 tenia l'òptim a la vora: k més gran, n_fft més petit;
    solapament només 50% i 75% (0 i 25% no aportaven res a W2)
  * la característica «img» ja no llegeix columnes sinó descriptors SIFT (només varia k)

Ús (des de l'arrel del repositori):
    python W3/BlocA/experiments/01_sweep.py                          # MFCC, graella reduïda
    python W3/BlocA/experiments/01_sweep.py --feature mel
    python W3/BlocA/experiments/01_sweep.py --feature img            # només varia k
    python W3/BlocA/experiments/01_sweep.py --feature mfcc --plots-only   # refà gràfiques del CSV existent
(el CSV es desa progressivament i es REPRÈN: les configuracions ja fetes no es recalculen)

Sortida a W3/BlocA/results/sweep/<feature>/: sweep_<feature>.csv, ranking.csv, analisi.md i gràfiques
  01_k.png · 02a/02b_finestra_*.png · 03a/03b_*.png · 04a/04b_matriu_*.png · 05a/05b_3d_*.png
"""
import argparse
import itertools
import sys

import _common
from _common import DEFAULT_KS, load_sweep, sweep_csv

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import sweep_plots
from src.config import SEED
from src.cv import fold_histograms, score_folds
from src.data import get_data


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=["mfcc", "mel", "img"])
    p.add_argument("--ks", type=int, nargs="+", default=None, help="per defecte, segons la característica")
    p.add_argument("--n_ffts", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--overlaps", type=float, nargs="+", default=[0.5, 0.75])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--plots-only", action="store_true", help="no calcula res; refà gràfiques i anàlisi del CSV")
    return p.parse_args()


def run(a):
    csv = sweep_csv(a.feature)
    csv.parent.mkdir(parents=True, exist_ok=True)
    ks = a.ks or DEFAULT_KS[a.feature]
    if a.feature == "img":          # la imatge ja està calculada: només té sentit variar k
        a.n_ffts, a.overlaps = [0], [0.0]
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(int(r["n_fft"]), round(float(r["overlap"]), 2), int(r["k"])) for r in rows}   # per reprendre

    for n_fft, ov in itertools.product(a.n_ffts, a.overlaps):
        todo = [k for k in ks if (n_fft, round(ov, 2), k) not in done]
        if not todo:
            continue
        tracks, y, _, folds = get_data(a.feature, n_fft, ov, a.folds)
        for k in todo:
            fd = fold_histograms(tracks, y, folds, k)                       # diccionari per fold
            for r in score_folds(fd, lambda: RandomForestClassifier(200, random_state=SEED, n_jobs=-1)):
                rows.append(dict(feature=a.feature, n_fft=n_fft, overlap=ov, k=k, **r))
            pd.DataFrame(rows)[["feature", "n_fft", "overlap", "k", "fold", "val_acc", "val_f1"]].to_csv(csv, index=False)
            last = [r["val_acc"] for r in rows[-a.folds:]]
            print(f"{a.feature} fft={n_fft:5d} ov={ov:.2f} k={k:4d} acc={sum(last)/len(last):.3f}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    a = parse()
    if a.plots_only:
        df = load_sweep(a.feature)
        if df is None:
            sys.exit(f"No hi ha cap sweep_{a.feature}.csv. Executa l'script sense --plots-only.")
    else:
        df = run(a)
    sweep_plots.make_all(df, a.feature)
