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
from src.config import RESULTS_DIR
from src.data import trainval_index
from src.pipeline import DEFAULTS, best_config, sweep_csv   # (re-exportats per als scripts)

FEATURES = ["mfcc", "mel"]                                   # FMA no té imatges d'espectrograma (no hi ha "img")
FEATURE_LABEL = {"mfcc": "MFCC (20)", "mel": "Log-mel (40)", "img": "Imatge (no disponible a FMA)"}
DEFAULT_KS = {"mfcc": [200, 500, 1000, 2000], "mel": [200, 500, 1000, 2000],
              "img": [50, 100, 200, 500, 1000]}   # la imatge només varia k (no té finestra)


def out_dir(section, feature=None):
    """results/<section>/<feature>/ (es crea si no existeix). Cada experiment té la seva carpeta."""
    d = RESULTS_DIR / section / (feature or "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_sweep(feature):
    p = sweep_csv(feature)
    return pd.read_csv(p) if p.exists() else None


def resolve_config(feature, n_fft=None, overlap=None, k=None):
    """Si no s'indica res, usa la MILLOR configuració de l'escombrat d'aquesta característica."""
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
