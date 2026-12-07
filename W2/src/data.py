"""Partició train/validation/test FIXA (es desa a results/split.json) + càrrega de dades."""
import json
import numpy as np
from sklearn.model_selection import train_test_split
from .config import RESULTS_DIR, SEED, VAL_SIZE, TEST_SIZE
from .cleaning import get_valid_files
from .features import extract_tracks

SPLIT_FILE = RESULTS_DIR / "split.json"


def make_split(files, y, seed=SEED):
    """Estratificada. Es desa per NOM de fitxer, així tothom usa exactament la mateixa partició."""
    if SPLIT_FILE.exists():
        saved = json.loads(SPLIT_FILE.read_text())
        pos = {f: i for i, f in enumerate(files)}
        return {k: np.array([pos[f] for f in v if f in pos]) for k, v in saved.items()}

    idx = np.arange(len(files))
    trval, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=seed)
    tr, va = train_test_split(trval, test_size=VAL_SIZE / (1 - TEST_SIZE),
                              stratify=y[trval], random_state=seed)
    split = {"train": tr, "val": va, "test": te}
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps({k: [files[i] for i in v] for k, v in split.items()}, indent=1))
    return split


def get_data(feature="mfcc", n_fft=2048, overlap=0.5, n_mfcc=20, n_mels=None):
    files, y, genres = get_valid_files()
    tracks = extract_tracks(files, feature, n_fft, overlap, n_mfcc, n_mels)
    split = make_split(files, y)
    return tracks, y, genres, split


def take(seq, idx):
    return [seq[i] for i in idx]
