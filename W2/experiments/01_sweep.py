"""D3/D4 — Sweep de k (mida del vocabulari) i de la finestra (n_fft, solapament) SOBRE VALIDATION.

Ús (des de l'arrel del repositori):
    python W2/experiments/01_sweep.py                       # MFCC, graella completa
    python W2/experiments/01_sweep.py --feature mel --seeds 3
    python W2/experiments/01_sweep.py --feature img         # només varia k
    python W2/experiments/01_sweep.py --feature mfcc --plots-only   # refà les gràfiques del CSV existent

Sortida a W2/results/sweep/<feature>/: sweep_<feature>.csv, ranking.csv, analisi.md i gràfiques
  01_k.png                        només varia k
  02a_finestra_mida.png           només varia n_fft
  02b_finestra_solapament.png     només varia el solapament
  03a_combinacions_k_finestra.png k × finestra
  03b_top10_configuracions.png    millors configuracions
  04a/04b_matriu_*.png            matrius (heatmaps)
  05a/05b_3d_*.png                superfícies 3D
"""
import argparse
import itertools
import sys

import _common
from _common import load_sweep, sweep_csv

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

import sweep_plots
from src.boaw import fit_dictionary, histograms
from src.config import SEED
from src.data import get_data, take


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=["mfcc", "mel", "img"])
    p.add_argument("--ks", type=int, nargs="+", default=[10, 50, 100, 200, 500])
    p.add_argument("--n_ffts", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    p.add_argument("--overlaps", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    p.add_argument("--seeds", type=int, default=1,
                   help="repeticions amb llavors diferents (K-Means i RF són aleatoris)")
    p.add_argument("--plots-only", action="store_true", help="no executa res; refà gràfiques i anàlisi del CSV")
    return p.parse_args()


def run(a):
    csv = sweep_csv(a.feature)
    csv.parent.mkdir(parents=True, exist_ok=True)
    if a.feature == "img":  # les imatges ja estan calculades: només té sentit variar k
        a.n_ffts, a.overlaps = [0], [0.0]
    rows = []
    for n_fft, ov in itertools.product(a.n_ffts, a.overlaps):
        tracks, y, _, idx = get_data(a.feature, n_fft, ov)
        tr_t, va_t = take(tracks, idx["train"]), take(tracks, idx["val"])
        ytr, yva = y[idx["train"]], y[idx["val"]]
        for k in a.ks:
            for s in range(a.seeds):
                scaler, km = fit_dictionary(tr_t, k, SEED + s)
                Htr, Hva = histograms(tr_t, scaler, km), histograms(va_t, scaler, km)
                rf = RandomForestClassifier(n_estimators=200, random_state=SEED + s, n_jobs=-1)
                pred = rf.fit(Htr, ytr).predict(Hva)
                rows.append(dict(feature=a.feature, n_fft=n_fft, overlap=ov, k=k, seed=s,
                                 val_acc=accuracy_score(yva, pred),
                                 val_f1=f1_score(yva, pred, average="macro")))
                print(f"{a.feature} fft={n_fft:5d} ov={ov:.2f} k={k:4d} seed={s} acc={rows[-1]['val_acc']:.3f}")
        pd.DataFrame(rows).to_csv(csv, index=False)  # es desa progressivament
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
