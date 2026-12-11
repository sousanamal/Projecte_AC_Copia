"""Gestió de particions (70/15/15 per artista) i K-fold agrupat sobre el dataset reduït (300 pistes)."""
import json
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from .cleaning import get_balanced_sample, get_valid_files
from .config import N_FOLDS, RESULTS_DIR, SAMPLE_CSV, SEED, SPLIT_NAMES
from .features import extract_tracks
from .split import check_no_leak, group_split

OWN_SPLIT = RESULTS_DIR / "split.json"


def get_artists(files):
    """Clau d'artista (normalitzada) de cada pista de `files` dins la mostra reduïda."""
    sample = get_balanced_sample(SAMPLE_CSV)
    key = dict(zip(sample["path"], sample["artist_key"]))
    return np.array([key[f] for f in files])


def make_split(files, y, seed=SEED, force=False):
    """Partició train/val/test per ARTISTA desada a results/split.json (sobre les 300 pistes)."""
    artists = get_artists(files)
    pos = {f: i for i, f in enumerate(files)}
    if OWN_SPLIT.exists() and not force:
        saved = json.loads(OWN_SPLIT.read_text(encoding="utf-8"))
        covered = {f for names in saved.values() for f in names}
        missing = [f for f in files if f not in covered]
        extra = [f for f in covered if f not in pos]
        if missing or extra:
            print("results/split.json no correspon a la mostra de 300 pistes; es regenerarà.")
            return make_split(files, y, seed=seed, force=True)
        split = {k: np.array([pos[f] for f in saved[k] if f in pos]) for k in SPLIT_NAMES}
    else:
        s, _ = group_split(y, artists, seed=seed)
        split = {name: np.where(s == i)[0] for i, name in enumerate(SPLIT_NAMES)}
        OWN_SPLIT.parent.mkdir(parents=True, exist_ok=True)
        OWN_SPLIT.write_text(json.dumps({k: [files[i] for i in v] for k, v in split.items()}, indent=1), encoding="utf-8")

    which = np.empty(len(files), dtype=int)
    for i, name in enumerate(SPLIT_NAMES):
        which[split[name]] = i
    bad = check_no_leak(which, artists)
    if bad:
        raise RuntimeError(f"FUGA PER ARTISTA: {len(bad)} artistes en més d'un conjunt (p. ex. {bad[0]})")
    return split


def trainval_index(files, y):
    """Índexs de train+validation (tot menys el test, ~255 pistes)."""
    s = make_split(files, y)
    return np.concatenate([s["train"], s["val"]])


def n_val():
    """Nombre total de pistes avaluades en K-fold (train+validation del dataset reduït)."""
    files, y, _ = get_valid_files()
    return len(trainval_index(files, y))


def make_folds(files, y, n_splits=N_FOLDS, seed=SEED):
    """K-fold estratificat per gènere i AGRUPAT per artista sobre train+validation."""
    tv = trainval_index(files, y)
    art = get_artists(files)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tv[a], tv[b]) for a, b in sgkf.split(tv, y[tv], groups=art[tv])]


def get_data(feature="mfcc", n_fft=512, overlap=0.5, n_folds=N_FOLDS):
    """Retorna (tracks, y, genres, folds) de les 300 pistes del dataset reduït."""
    files, y, genres = get_valid_files()
    tracks = extract_tracks(files, feature, n_fft, overlap)
    return tracks, y, genres, make_folds(files, y, n_folds)


def take(seq, idx):
    return [seq[i] for i in idx]


def random_split_indices(y, seed=SEED):
    """Partició aleatòria estratificada per gènere (70/15/15) sobre les 300 pistes."""
    idx = np.arange(len(y))
    train, rest = train_test_split(idx, train_size=0.70, random_state=seed, stratify=y)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed + 1, stratify=y[rest])
    return {"train": np.asarray(train), "val": np.asarray(val), "test": np.asarray(test)}


def artist_split_indices(y, artists, seed=SEED):
    """Partició agrupada per artista (70/15/15) sobre les 300 pistes."""
    split_id, info = group_split(y, artists, seed=seed)
    split = {name: np.where(split_id == i)[0] for i, name in enumerate(SPLIT_NAMES)}
    if any(len(split.get(name, [])) == 0 for name in SPLIT_NAMES):
        raise RuntimeError("Artist split ha generat un subconjunt buit.")
    return split, info


# ------------------------------------------------------------------------------------------------
# Particions per ESTRATÈGIA ("artist" o "random"): les fan servir l'escombrat i els classificadors,
# de manera que tot l'entrenament es fa una vegada amb el split per artista i una altra amb l'aleatori.
# ------------------------------------------------------------------------------------------------
def strategy_split(files, y, strategy, seed=SEED):
    """{"train","val","test"} -> índexs. artist = results/split.json (per artista); random = aleatori estratificat."""
    if strategy == "artist":
        return make_split(files, y, seed=seed)
    if strategy == "random":
        return random_split_indices(y, seed)
    raise ValueError(f"Estratègia desconeguda: {strategy}")


def holdout(files, y, strategy, seed=SEED):
    """UNA sola partició train -> validation (sense K-fold) per a l'escombrat. Format [(idx_train, idx_val)]."""
    s = strategy_split(files, y, strategy, seed)
    return [(np.asarray(s["train"]), np.asarray(s["val"]))]


def strategy_folds(files, y, strategy, n_splits=N_FOLDS, seed=SEED):
    """K folds sobre train+validation de l'estratègia (per als CLASSIFICADORS).
    artist -> StratifiedGroupKFold agrupat per artista (cap artista a train i val d'un mateix fold);
    random -> StratifiedKFold (els artistes es poden repetir entre train i val, com en un split aleatori)."""
    if strategy == "artist":
        return make_folds(files, y, n_splits, seed)
    s = strategy_split(files, y, strategy, seed)
    tv = np.concatenate([s["train"], s["val"]])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tv[a], tv[b]) for a, b in skf.split(tv, y[tv])]


def get_tracks(feature="mfcc", n_fft=512, overlap=0.5):
    """(tracks, y, genres, files) de les 300 pistes, sense partició."""
    files, y, genres = get_valid_files()
    return extract_tracks(files, feature, n_fft, overlap), y, genres, files
