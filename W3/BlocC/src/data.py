"""Partició de les dades (Bloc C): TEST/VALIDATION/TRAIN AGRUPATS PER ARTISTA + K-FOLD agrupat sobre train+validation.

Mateixa interfície que W3/BlocA/src/data.py (make_split, trainval_index, make_folds, get_data, take), però:
  * la partició 70/15/15 es fa repartint ARTISTES (src/split.py), no pistes: cap artista és a dos conjunts;
  * els K folds sobre train+validation es fan amb StratifiedGroupKFold: tampoc no comparteixen artistes.

  [ ------ train (70%) ------ ][ val (15%) ][ test (15%) ]      <- cada artista és a UN sol conjunt
  [ ---------- train+validation (85%) ---------- ]
    fold1 | fold2 | fold3 | fold4 | fold5       <- cada artista és a UN sol fold; el test no es toca

La partició es desa a results/split.json (mateix format que W2/results/split.json: {"train": [...], "val": [...],
"test": [...]} amb rutes 'genere/nom.mp3') i és la que es llegeix a partir d'aleshores."""
import json

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .cleaning import get_valid_files
from .config import N_FOLDS, RESULTS_DIR, SEED, SPLIT_NAMES
from .features import extract_tracks
from .metadata import load_metadata
from .split import check_no_leak, group_split

OWN_SPLIT = RESULTS_DIR / "split.json"


def get_artists(files):
    """Clau d'artista (normalitzada) de cada pista de `files`, en el mateix ordre."""
    m = load_metadata()
    key = dict(zip(m["path"], m["artist_key"]))
    return np.array([key[f] for f in files])


def make_split(files, y, seed=SEED, force=False):
    """Partició train/val/test per ARTISTA, retornada com a índexs sobre `files`.
    Si results/split.json existeix, s'hi reutilitza (així el test no canvia mai); si no, es crea i es desa.
    force=True la torna a crear."""
    artists = get_artists(files)
    pos = {f: i for i, f in enumerate(files)}
    if OWN_SPLIT.exists() and not force:
        saved = json.loads(OWN_SPLIT.read_text())
        covered = {f for names in saved.values() for f in names}
        missing = [f for f in files if f not in covered]
        if missing:
            raise RuntimeError(f"results/split.json no inclou {len(missing)} pistes vàlides (p. ex. {missing[0]}). "
                               "Si el CSV o la neteja han canviat, refés-lo: "
                               "python W3/BlocC/experiments/01_split_per_artista.py --force")
        split = {k: np.array([pos[f] for f in saved[k] if f in pos]) for k in SPLIT_NAMES}
    else:
        s, _ = group_split(y, artists, seed=seed)
        split = {name: np.where(s == i)[0] for i, name in enumerate(SPLIT_NAMES)}
        OWN_SPLIT.parent.mkdir(parents=True, exist_ok=True)
        OWN_SPLIT.write_text(json.dumps({k: [files[i] for i in v] for k, v in split.items()}, indent=1))
    which = np.empty(len(files), dtype=int)
    for i, name in enumerate(SPLIT_NAMES):
        which[split[name]] = i
    bad = check_no_leak(which, artists)
    if bad:                                                           # defensa: no s'hauria de poder donar mai
        raise RuntimeError(f"FUGA PER ARTISTA: {len(bad)} artistes són a més d'un conjunt (p. ex. {bad[0]})")
    return split


def trainval_index(files, y):
    """Índexs de train+validation (tot menys el test)."""
    s = make_split(files, y)
    return np.concatenate([s["train"], s["val"]])


def make_folds(files, y, n_splits=N_FOLDS, seed=SEED):
    """K-fold estratificat per gènere i AGRUPAT per artista sobre train+validation.
    Retorna [(idx_train_fold, idx_val_fold), ...]. Amb la mateixa llavor els folds són SEMPRE els mateixos per a totes
    les configuracions: les comparacions entre configuracions són aparellades (mateixes pistes)."""
    tv = trainval_index(files, y)
    art = get_artists(files)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tv[a], tv[b]) for a, b in sgkf.split(tv, y[tv], groups=art[tv])]


def get_data(feature="mfcc", n_fft=2048, overlap=0.5, n_folds=N_FOLDS, sift_step=None, sift_size=None):
    """Retorna (tracks, y, genres, folds). `tracks[i]` = matriu de frames de la pista i.
    `sift_step`/`sift_size` només s'usen amb feature="img" (SIFT dens); si són None s'usen els de config.py."""
    files, y, genres = get_valid_files()
    tracks = extract_tracks(files, feature, n_fft, overlap)            # (FMA no té imatges: sift_* s'ignoren)
    return tracks, y, genres, make_folds(files, y, n_folds)


def holdout_split(files, y):
    """UNA sola partició train -> validation (la de split.json; el test no es toca). La fa servir l'escombrat
    (calibració de paràmetres de MFCC, log-mel i SIFT), que NO fa K-fold. Retorna [(idx_train, idx_val)] amb el
    mateix format que make_folds, de manera que src/cv.py funciona igual."""
    s = make_split(files, y)
    return [(np.asarray(s["train"]), np.asarray(s["val"]))]


def get_data_holdout(feature="mfcc", n_fft=2048, overlap=0.5, sift_step=None, sift_size=None):
    """Com get_data però amb una sola partició train/validation en lloc dels K folds."""
    files, y, genres = get_valid_files()
    tracks = extract_tracks(files, feature, n_fft, overlap)            # (FMA no té imatges: sift_* s'ignoren)
    return tracks, y, genres, holdout_split(files, y)


def get_data_cfg(feature, cfg, n_folds=N_FOLDS):
    """Com get_data però a partir d'un diccionari de configuració (el que retorna l'escombrat):
    {n_fft, overlap, k[, sift_step, sift_size]}."""
    return get_data(feature, int(cfg.get("n_fft", 0)), float(cfg.get("overlap", 0.0)), n_folds,
                    sift_step=cfg.get("sift_step") or None, sift_size=cfg.get("sift_size") or None)


def take(seq, idx):
    return [seq[i] for i in idx]
