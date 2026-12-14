"""Partició de les dades (W3): TEST fix com a W2 + K-FOLD sobre train+validation.

  [ ---------- train+validation (85%) ---------- ][ test (15%) ]
    fold1 | fold2 | fold3 | fold4 | fold5            <- no es toca fins a l'avaluació final
  Cada fold és validació una vegada i train les altres quatre.
"""
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from .config import RESULTS_DIR, W2_SPLIT, SEED, VAL_SIZE, TEST_SIZE, N_FOLDS
from .cleaning import get_valid_files
from .features import extract_tracks

OWN_SPLIT = RESULTS_DIR / "split.json"


def make_split(files, y, seed=SEED):
    """Partició train/val/test per NOM de fitxer. Si existeix la de W2 s'hi reutilitza (així el test és
    exactament el mateix); si no, es crea amb el mateix procediment que W2 i es desa aquí."""
    src = W2_SPLIT if W2_SPLIT.exists() else (OWN_SPLIT if OWN_SPLIT.exists() else None)
    if src is not None:
        saved = json.loads(src.read_text())
        pos = {f: i for i, f in enumerate(files)}
        return {k: np.array([pos[f] for f in v if f in pos]) for k, v in saved.items()}
    idx = np.arange(len(files))
    trval, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=seed)
    tr, va = train_test_split(trval, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=y[trval], random_state=seed)
    split = {"train": tr, "val": va, "test": te}
    OWN_SPLIT.parent.mkdir(parents=True, exist_ok=True)
    OWN_SPLIT.write_text(json.dumps({k: [files[i] for i in v] for k, v in split.items()}, indent=1))
    return split


def trainval_index(files, y):
    """Índexs de train+validation (tot menys el test)."""
    s = make_split(files, y)
    return np.concatenate([s["train"], s["val"]])


def make_folds(files, y, n_splits=N_FOLDS, seed=SEED):
    """K-fold estratificat sobre train+validation. Retorna [(idx_train_fold, idx_val_fold), ...].
    Amb la mateixa llavor els folds són SEMPRE els mateixos per a totes les configuracions: així les
    comparacions entre configuracions són aparellades (mateixes pistes)."""
    tv = trainval_index(files, y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tv[a], tv[b]) for a, b in skf.split(tv, y[tv])]


def get_data(feature="mfcc", n_fft=2048, overlap=0.5, n_folds=N_FOLDS, sift_step=None, sift_size=None):
    """Retorna (tracks, y, genres, folds). `tracks[i]` = matriu de frames de la pista i.
    `sift_step`/`sift_size` només s'usen amb feature="img" (SIFT dens); si són None s'usen els de config.py."""
    files, y, genres = get_valid_files()
    tracks = extract_tracks(files, feature, n_fft, overlap, sift_step=sift_step, sift_size=sift_size)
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
    tracks = extract_tracks(files, feature, n_fft, overlap, sift_step=sift_step, sift_size=sift_size)
    return tracks, y, genres, holdout_split(files, y)


def get_data_cfg(feature, cfg, n_folds=N_FOLDS):
    """Com get_data però a partir d'un diccionari de configuració (el que retorna l'escombrat):
    {n_fft, overlap, k[, sift_step, sift_size]}."""
    return get_data(feature, int(cfg.get("n_fft", 0)), float(cfg.get("overlap", 0.0)), n_folds,
                    sift_step=cfg.get("sift_step") or None, sift_size=cfg.get("sift_size") or None)


def take(seq, idx):
    return [seq[i] for i in idx]
