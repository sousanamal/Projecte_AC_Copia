"""Punt d'entrada de dades BoAW i gestió de configuracions òptimes (dataset reduït 300 pistes)."""
import numpy as np
import pandas as pd

from .boaw import fit_dictionary, histograms
from .cleaning import get_valid_files
from .config import DEFAULTS, RESULTS_DIR, SEED
from .data import get_artists, get_data, make_split, take


def sweep_csv(feature, strategy="artist", stage=2):
    """CSV de l'escombrat (sense K-fold) d'una estratègia de partició: results/sweep/<estratègia>/<feature>/etapa<stage>_<feature>.csv"""
    return RESULTS_DIR / "sweep" / strategy / feature / f"etapa{stage}_{feature}.csv"


def load_sweep(feature, strategy="artist"):
    p = sweep_csv(feature, strategy)
    return pd.read_csv(p) if p.exists() else None


def best_config(feature, strategy="artist"):
    """Millor configuració (n_fft, overlap, k) de l'escombrat (accuracy a validation) per a l'estratègia.
    Es busca a l'etapa 2; si no hi és, la millor de l'etapa 1 (k fixa). Si no hi ha res, None."""
    for stage in (2, 1):
        p = sweep_csv(feature, strategy, stage)
        if p.exists():
            df = pd.read_csv(p)
            g = df.groupby(["n_fft", "overlap", "k"]).val_acc.mean().reset_index()
            r = g.loc[g.val_acc.idxmax()]
            return dict(n_fft=int(r.n_fft), overlap=float(r.overlap), k=int(r.k))
    return None


def resolve_config(feature, n_fft=None, overlap=None, k=None, strategy="artist"):
    """Resol la configuració a utilitzar (manual, millor de l'escombrat de l'estratègia, o per defecte)."""
    if n_fft is None and overlap is None and k is None:
        b = best_config(feature, strategy)
        if b:
            print(f"Configuració = millor de l'escombrat ({strategy}, {feature}): {b}")
            return b, f"millor de l'escombrat (split {strategy}, sense K-fold)"
        print("AVÍS: no hi ha escombrat; s'usen els valors per defecte", DEFAULTS)
    cfg = dict(
        n_fft=DEFAULTS["n_fft"] if n_fft is None else n_fft,
        overlap=DEFAULTS["overlap"] if overlap is None else overlap,
        k=DEFAULTS["k"] if k is None else k,
    )
    return cfg, "manual / per defecte"


def get_bovw_dataset(feature="mfcc", cfg=None):
    """Retorna el dataset reduït (300 pistes) amb histogrames BoAW i índexs de partició per artista."""
    cfg = cfg or best_config(feature) or DEFAULTS
    tracks, y, genres, folds = get_data(feature, cfg["n_fft"], cfg["overlap"])
    files, _, _ = get_valid_files()
    split = make_split(files, y)
    tv = np.concatenate([split["train"], split["val"]])
    model = fit_dictionary(take(tracks, tv), cfg["k"], SEED)
    H = histograms(tracks, model)
    return dict(
        H=H,
        y=y,
        genres=genres,
        files=files,
        folds=folds,
        idx_trainval=tv,
        idx_test=split["test"],
        idx_train=split["train"],
        idx_val=split["val"],
        artists=get_artists(files),
        cfg=cfg,
        model=model,
    )
