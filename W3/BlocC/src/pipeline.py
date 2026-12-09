"""PUNT D'ENTRADA DEL BLOC C: el mateix `get_bovw_dataset()` que al Bloc A, però sobre FMA i amb partició per artista.
Retorna EXACTAMENT les mateixes claus que A (H, y, genres, files, folds, idx_trainval, idx_test, cfg, model) i, a més,
`artists` (clau d'artista de cada pista) i `idx_train`/`idx_val`, perquè l'avaluació per artista es pugui comprovar.

(Text original del Bloc A) PUNT D'ENTRADA PER AL BLOC B (entrenament no supervisat) i per a qualsevol ús posterior.

Per què així: el BoAW (extreure característiques -> K-Means -> histograma) és el que converteix cada
cançó en un vector. L'aprenentatge no supervisat treballa sobre aquests vectors, així que
la companya només ha de cridar `get_bovw_dataset()` i obté exactament la mateixa representació que
el classificador, amb la millor configuració trobada a l'escombrat de A (cap codi duplicat):

    from src.pipeline import get_bovw_dataset
    D = get_bovw_dataset("mfcc")
    X, y = D["H"][D["idx_trainval"]], D["y"][D["idx_trainval"]]   # y NOMÉS per avaluar els clústers
    # D["folds"]: els mateixos K folds que usa A, si cal validar el clustering per folds

El diccionari (K-Means) és no supervisat: aquí s'ajusta amb els frames de train+validation, sense etiquetes
i sense tocar el test. (Per a una avaluació SUPERVISADA sense fuga cal reajustar-lo dins de cada fold:
vegeu src/cv.py.)
"""
import numpy as np
import pandas as pd
from .boaw import fit_dictionary, histograms
from .cleaning import get_valid_files
from .config import RESULTS_DIR, SEED
from .data import get_artists, get_data, make_split, take

DEFAULTS = dict(n_fft=512, overlap=0.5, k=500)       # valors de partida (millor de W2/GTZAN), si encara no hi ha escombrat al Bloc C


def sweep_csv(feature):
    return RESULTS_DIR / "sweep" / feature / f"sweep_{feature}.csv"


def best_config(feature):
    """Millor configuració (n_fft, overlap, k) de l'escombrat K-fold de la característica, o None."""
    p = sweep_csv(feature)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    g = df.groupby(["n_fft", "overlap", "k"]).val_acc.mean().reset_index()
    r = g.loc[g.val_acc.idxmax()]
    return dict(n_fft=int(r.n_fft), overlap=float(r.overlap), k=int(r.k))


def get_bovw_dataset(feature="mfcc", cfg=None):
    """Histogrames BoAW de TOTES les pistes amb la configuració indicada (o la millor de l'escombrat)."""
    cfg = cfg or best_config(feature) or DEFAULTS
    tracks, y, genres, folds = get_data(feature, cfg["n_fft"], cfg["overlap"])
    files, _, _ = get_valid_files()
    split = make_split(files, y)
    tv = np.concatenate([split["train"], split["val"]])
    model = fit_dictionary(take(tracks, tv), cfg["k"], SEED)        # diccionari sense etiquetes ni test
    H = histograms(tracks, model)
    return dict(H=H, y=y, genres=genres, files=files, folds=folds, idx_trainval=tv,
                idx_test=split["test"], idx_train=split["train"], idx_val=split["val"],
                artists=get_artists(files), cfg=cfg, model=model)
