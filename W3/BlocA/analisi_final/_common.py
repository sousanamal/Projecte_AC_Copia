"""Utilitats compartides de l'anàlisi final W2 vs W3.  NOMÉS LLEGEIX csv/json dels resultats: no en modifica cap.
Sortida: W3/BlocA/analisi_final/results/<sweep|confidence|classifiers|comparison>/
Si algun fitxer de W2 no existeix (p. ex. sweep_<feature>.csv), s'usen els valors del README (D3-D6) com a reserva i es diu al peu del gràfic."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("AC_REPO", HERE.parents[2]))          # arrel del repositori
W2R = REPO / "W2" / "results"
W3R = REPO / "W3" / "BlocA" / "results"
OUT = Path(os.environ.get("AC_OUT", HERE / "results"))

FEATURES = ["mfcc", "mel", "img"]
NAME = {"mfcc": "MFCC (20)", "mel": "Log-mel (40)", "img": "Imatge · SIFT dens (128)"}
COL = {"mfcc": "tab:blue", "mel": "tab:orange", "img": "tab:green"}
MODELS = {"logreg": "Reg. logística", "random_forest": "Random Forest", "svm": "SVM-RBF"}
CFG = ["n_fft", "overlap", "sift_step", "sift_size"]
CHOSEN = dict(n_fft=1024, overlap=0.25)      # finestra que el grup vol justificar per cost (canvieu-la aquí)
W2C = "#444444"
CHANCE = 0.10

# ---- valors de W2 del README (només reserva si no hi ha els CSV de W2) ----
W2_K = {"mfcc": {10: .507, 50: .627, 100: .676, 200: .651, 500: .680},      # n_fft=2048, ov=50%
        "mel": {10: .491, 50: .593, 100: .627, 200: .644, 500: .658},
        "img": {10: .43, 50: .591, 100: .59, 200: .59, 500: .578}}
W2_WIN = {"mfcc": {512: .718, 1024: .706, 2048: .680, 4096: .687},           # k=500, ov=50%
          "mel": {512: .711, 1024: .695, 2048: .658, 4096: .616}}
W2_OV = {"mfcc": {0: .689, .25: .675, .5: .680, .75: .695},                   # k=500, n_fft=2048
         "mel": {0: .662, .25: .673, .5: .658, .75: .647}}
W2_BEST = {"mfcc": dict(acc=.718, cfg="fft=512, ov=50%", k=500), "mel": dict(acc=.711, cfg="fft=512, ov=50%", k=500),
           "img": dict(acc=.591, cfg="columnes", k=50)}
W2_CLF = {"mfcc": {"svm": .753, "logreg": .747, "random_forest": .707, "knn": .627, "nb": .547},
          "mel": {"svm": .680, "logreg": .680, "random_forest": .720, "knn": .553, "nb": .520},
          "img": {"svm": .593, "logreg": .480, "random_forest": .593, "knn": .400, "nb": .440}}
W2_CONF = {"mfcc": dict(top1=.707, top2=.860, top3=.960, conf_quan_encerta=.510, conf_quan_falla=.345, segona_opcio_correcta_quan_falla=.52, ece=.248),
           "mel": dict(top1=.720, top2=.887, top3=.933, conf_quan_encerta=.492, conf_quan_falla=.346, segona_opcio_correcta_quan_falla=.60, ece=.269),
           "img": dict(top1=.560, top2=.760, top3=.833, conf_quan_encerta=.464, conf_quan_falla=.309, segona_opcio_correcta_quan_falla=.45, ece=.166)}


def read(p):
    p = Path(p)
    return pd.read_csv(p) if p.exists() else None


def read_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else {}


def binom_se(p, n):
    p = np.asarray(p, dtype=float)
    return np.sqrt(p * (1 - p) / n)


def agg_cfg(df):
    """Una fila per (configuració, k): accuracy mitjana, error estàndard binomial, frames/pista i temps."""
    df = df.copy()
    for c in CFG:
        if c not in df: df[c] = 0
    for c, d in [("n_val", 150), ("frames_per_pista", np.nan), ("temps_s", np.nan), ("train_acc", np.nan)]:
        if c not in df: df[c] = d
    g = (df.groupby(CFG + ["k"]).agg(acc=("val_acc", "mean"), n_val=("n_val", "max"), frames=("frames_per_pista", "mean"),
                                     temps=("temps_s", "mean"), train=("train_acc", "mean")).reset_index())
    g["se"] = binom_se(g.acc, g.n_val.fillna(150))
    return g


def w3_stage(f, s):
    df = read(W3R / "sweep" / f / f"etapa{s}_{f}.csv")
    if df is None:
        raise FileNotFoundError(f"Falta {W3R / 'sweep' / f / f'etapa{s}_{f}.csv'}")
    return df


def w2_sweep(f):
    """Sweep de W2 agregat per (n_fft, overlap, k) o None si no es pot llegir."""
    df = read(W2R / "sweep" / f / f"sweep_{f}.csv")
    if df is None or "k" not in df: return None
    acc = next((c for c in ["val_acc", "val_accuracy", "accuracy"] if c in df), None)
    if acc is None: return None
    df = df.rename(columns={acc: "val_acc"})
    for c in ["n_fft", "overlap"]:
        if c not in df: df[c] = 0
    if df.overlap.max() > 1: df["overlap"] = df.overlap / 100
    g = df.groupby(["n_fft", "overlap", "k"]).val_acc.mean().reset_index().rename(columns={"val_acc": "acc"})
    g["se"] = binom_se(g.acc, 150)
    return g


def lab(f, r, k=False):
    s = f"step={int(r.sift_step)}, size={int(r.sift_size)}" if f == "img" else f"fft={int(r.n_fft)}, ov={float(r.overlap):.0%}"
    return s + (f", k={int(r.k)}" if k else "")


def cfg_text(f):
    c = read_json(W3R / "classifiers" / f / "config.json")
    if not c: return ""
    return lab(f, pd.Series({"n_fft": c.get("n_fft", 0), "overlap": c.get("overlap", 0), "sift_step": c.get("sift_step", 0),
                             "sift_size": c.get("sift_size", 0), "k": c.get("k", 0)}), True)


def log_ticks(ax, ks):
    ax.set_xscale("log"); ks = sorted(set(int(k) for k in ks))
    ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks], rotation=45, fontsize=8); ax.minorticks_off()


def save(fig, section, name, caption=None):
    d = OUT / section; d.mkdir(parents=True, exist_ok=True)
    if caption: fig.text(0.5, 0.008, caption, ha="center", va="bottom", fontsize=7.5, color="dimgray", wrap=True)
    fig.tight_layout(rect=(0, 0.06 if caption else 0, 1, 0.97))
    fig.savefig(d / name, dpi=150); plt.close(fig)
    print("  ->", (d / name).relative_to(OUT.parent) if OUT.parent in (d / name).parents else d / name)


def safe(fn, *a):
    try:
        fn(*a)
    except Exception as e:                      # un gràfic que falla no atura la resta
        print(f"  [AVÍS] {fn.__name__}{a}: {type(e).__name__}: {e}")
