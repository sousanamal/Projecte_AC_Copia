"""Utilitats compartides pels scripts d'experiments del Bloc C (NO és codi de src/).
Mateixes funcions que W3/BlocA/experiments/_common.py: els scripts 01-04 del Bloc A funcionen copiats aquí."""
import json
import sys
from pathlib import Path

C = Path(__file__).resolve().parents[1]                       # W3/BlocC
if str(C) not in sys.path:
    sys.path.insert(0, str(C))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src.cleaning import get_valid_files
from src.config import RESULTS_DIR, K_FIX, TOP_N
from src.data import trainval_index
from src.pipeline import CFG_COLS, DEFAULTS, best_config, sweep_csv, sweep_stage_csv   # (re-exportats per als scripts)

FEATURES = ["mfcc", "mel"]                                   # FMA no té imatges d'espectrograma (no hi ha "img")
FEATURE_LABEL = {"mfcc": "MFCC (20)", "mel": "Log-mel (40)", "img": "Imatge (no disponible a FMA)"}

# ---- Graelles de l'escombrat en dues etapes (01_sweep.py) ----
# Etapa 1 (k = K_FIX): ÀUDIO -> mida de finestra × solapament. Com que k és fixa, la graella de finestres pot ser
#   més àmplia que abans: s'hi afegeix n_fft=128 (abans l'òptim de MFCC era a 256, la VORA inferior) i el
#   solapament 25% (per veure la tendència completa 25→50→75%).
WINDOW_NFFTS = [128, 256, 512, 1024]
WINDOW_OVERLAPS = [0.25, 0.5, 0.75]
# Etapa 1 (k = K_FIX): IMATGE -> paràmetres del SIFT dens. step = distància entre punts (més petit = més
#   descriptors per imatge); size = mida del tros que descriu cada punt (més gran = patrons més amplis).
#   size < step deixa forats entre trossos; size > step els fa solapar. Imatges de 432×288 px.
SIFT_STEPS = [8, 12, 16]
SIFT_SIZES = [8, 16, 24, 32]
# Etapa 2: k sobre les TOP_N millors configuracions de l'etapa 1 (la mateixa graella per a les tres característiques,
#   de manera que les corbes de k es poden comparar directament).
STAGE2_KS = [200, 500, 1000, 2000, 3000]   # 100 ja era clarament pitjor; 3000 comprova la vora (abans l'òptim era sovint a 2000)


def out_dir(section, feature=None):
    """results/<section>/<feature>/ (es crea si no existeix). Cada experiment té la seva carpeta."""
    d = RESULTS_DIR / section / (feature or "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_sweep(feature):
    p = sweep_csv(feature)
    return pd.read_csv(p) if p.exists() else None


def resolve_config(feature, n_fft=None, overlap=None, k=None):
    """Si no s'indica res, usa la MILLOR configuració de l'escombrat d'aquesta característica
    (per a «img» inclou també sift_step i sift_size)."""
    if n_fft is None and overlap is None and k is None:
        b = best_config(feature)
        if b:
            print(f"Configuració = millor de l'escombrat ({feature}): {b}")
            return b, "millor de l'escombrat K-fold"
        print("AVÍS: no hi ha escombrat; s'usen els valors per defecte", DEFAULTS)
    cfg = dict(n_fft=DEFAULTS["n_fft"] if n_fft is None else n_fft,
               overlap=DEFAULTS["overlap"] if overlap is None else overlap,
               k=DEFAULTS["k"] if k is None else k)
    return cfg, "manual / per defecte"


def cfg_label(feature, cfg):
    """Text curt d'una configuració per a títols i taules."""
    if feature == "img":
        s = f"step={cfg.get('sift_step', '-')}, size={cfg.get('sift_size', '-')}" if cfg.get("sift_step") else "SIFT (config.py)"
    else:
        s = f"n_fft={int(cfg['n_fft'])}, ov={float(cfg['overlap']):.0%}"
    return s + (f", k={int(cfg['k'])}" if "k" in cfg and cfg["k"] is not None else "")


def chance():
    """Accuracy de l'atzar = 1 / nombre de gèneres (10% a GTZAN, 33% a FMA del Bloc C)."""
    _, _, genres = get_valid_files()
    return 1.0 / len(genres)


def n_val():
    """Nombre de pistes avaluades en total amb K-fold (train+validation: cada pista és validació un cop)."""
    files, y, _ = get_valid_files()
    return len(trainval_index(files, y))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def paired(a, b):
    """Diferència aparellada (mateixos folds) entre dues sèries de accuracy per fold.
    Els folds no són independents: «supera el soroll» (|Δ| > 2·EE) és orientatiu."""
    d = np.asarray(a) - np.asarray(b)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(mean=float(d.mean()), se=float(se), wins=int((d > 0).sum()), n=len(d),
                verdict="supera el soroll" if len(d) > 1 and abs(d.mean()) > 2 * se else "dins del soroll")
