"""Utilitats compartides pels scripts d'experiments (NO és codi de src/)."""
import json
import shutil
import sys
from pathlib import Path

W2 = Path(__file__).resolve().parents[1]
if str(W2) not in sys.path:
    sys.path.insert(0, str(W2))

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from src.config import RESULTS_DIR

FEATURES = ["mfcc", "mel", "img"]
FEATURE_LABEL = {"mfcc": "MFCC (20)", "mel": "Log-mel (40)", "img": "Imatge d'espectrograma (64)"}
DEFAULTS = dict(n_fft=2048, overlap=0.5, k=100)


def out_dir(section, feature=None):
    """results/<section>/<feature>/ (es crea si no existeix)."""
    d = RESULTS_DIR / section / (feature or "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def sweep_csv(feature):
    return RESULTS_DIR / "sweep" / feature / f"sweep_{feature}.csv"


def load_sweep(feature):
    """Carrega el CSV del sweep. Si només existeix a la ubicació antiga, el copia a la nova."""
    p = sweep_csv(feature)
    if not p.exists():
        old = RESULTS_DIR / f"sweep_{feature}.csv"
        if not old.exists():
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(old, p)
        print(f"[migració] {old.name} copiat a {p.relative_to(RESULTS_DIR.parent)}")
    return pd.read_csv(p)


def best_config(feature):
    df = load_sweep(feature)
    if df is None:
        return None
    g = df.groupby(["n_fft", "overlap", "k"]).val_acc.mean().reset_index()
    r = g.loc[g.val_acc.idxmax()]
    return dict(n_fft=int(r.n_fft), overlap=float(r.overlap), k=int(r.k))


def resolve_config(feature, n_fft=None, overlap=None, k=None):
    """Si no s'indica res, usa la MILLOR configuració del sweep d'aquesta característica."""
    if n_fft is None and overlap is None and k is None:
        b = best_config(feature)
        if b:
            print(f"Configuració = millor del sweep ({feature}): {b}")
            return b, "millor del sweep (validation)"
        print("AVÍS: no hi ha sweep; s'usen els valors per defecte", DEFAULTS)
    cfg = dict(n_fft=DEFAULTS["n_fft"] if n_fft is None else n_fft,
               overlap=DEFAULTS["overlap"] if overlap is None else overlap,
               k=DEFAULTS["k"] if k is None else k)
    return cfg, "manual / per defecte"


def n_val():
    p = RESULTS_DIR / "split.json"
    if p.exists():
        return len(json.loads(p.read_text())["val"])
    return None


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))
