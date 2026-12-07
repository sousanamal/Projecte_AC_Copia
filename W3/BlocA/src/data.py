"""Partició: el TEST és el mateix que a W2 (no es toca). Sobre train+validation es fa K-fold estratificat."""
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from .config import RESULTS_DIR, W2_SPLIT, SEED, VAL_SIZE, TEST_SIZE, N_FOLDS
from .cleaning import get_valid_files
from .features import extract_tracks

OWN_SPLIT = RESULTS_DIR / "split.json"


def load_split(files, y, seed=SEED):
    """Reutilitza W2/results/split.json (així el test és el mateix). Si no existeix, el crea amb el
    mateix procediment que W2 i el desa a W3/BlocA/results/split.json."""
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


def get_folds(files, y, n_splits=N_FOLDS, seed=SEED):
    """K-fold estratificat sobre train+validation. Retorna (folds, split, trainval_idx).
    folds = [(idx_train_fold, idx_val_fold), ...] (índexs globals). Els folds són sempre els mateixos
    (mateixa llavor) per a totes les configuracions: així les comparacions són aparellades."""
    split = load_split(files, y)
    tv = np.concatenate([split["train"], split["val"]])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [(tv[a], tv[b]) for a, b in skf.split(tv, y[tv])]
    return folds, split, tv


def get_data(feature="mfcc", n_fft=2048, overlap=0.5, n_folds=N_FOLDS):
    files, y, genres = get_valid_files()
    tracks = extract_tracks(files, feature, n_fft, overlap)
    folds, split, tv = get_folds(files, y, n_folds)
    return dict(tracks=tracks, y=y, genres=genres, files=files, folds=folds, split=split, tv=tv)


def take(seq, idx):
    return [seq[i] for i in idx]
