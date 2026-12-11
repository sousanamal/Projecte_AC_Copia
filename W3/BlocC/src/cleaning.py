"""Neteja i selecció exclusivament de la mostra reduïda de 300 pistes vàlides."""
import librosa
import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    GENRES,
    MAX_DURATION,
    MIN_DURATION,
    N_PER_GENRE,
    RMS_THRESHOLD,
    SAMPLE_CSV,
    SEED,
    VAR_THRESHOLD,
)
from .metadata import artist_key, load_metadata


def inspect_audio(path):
    """Retorna la llista de motius de descart (buida => fitxer vàlid)."""
    if not path.exists():
        return ["Fitxer no trobat"]

    try:
        audio, sr = librosa.load(path, sr=None, mono=True)
    except Exception as e:
        return [f"Error de lectura/decodificació: {type(e).__name__}: {e}"]

    reasons = []
    n = len(audio)
    dur = n / sr if sr > 0 else 0

    if n == 0:
        return ["Sense mostres"]

    if not (MIN_DURATION <= dur <= MAX_DURATION):
        reasons.append(f"Durada anormal: {dur:.2f} s")

    if not np.isfinite(audio).all():
        reasons.append("NaN o Inf")
    else:
        if np.sqrt(np.mean(audio ** 2)) < RMS_THRESHOLD:
            reasons.append("Senyal silenciós")
        if np.var(audio) < VAR_THRESHOLD:
            reasons.append("Senyal constant")

    return reasons


def get_balanced_sample(out_path=SAMPLE_CSV, n_per_genre=N_PER_GENRE, seed=SEED, force=False, check_audio=True):
    """Construeix o reutilitza el DataFrame reduït de 300 pistes vàlides (100 per gènere)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        old = pd.read_csv(out_path)
        valid = (
            len(old) == n_per_genre * len(GENRES)
            and set(old.genre) == set(GENRES)
            and (old.groupby("genre").size() == n_per_genre).all()
        )
        if valid and (not check_audio or all(not inspect_audio(DATA_DIR / p) for p in old.path)):
            if "artist_key" not in old.columns:
                old["artist_key"] = old["artist"].map(artist_key)
            return old
        print("La mostra existent no és vàlida; es crearà de nou.")

    meta = load_metadata()
    chosen = []
    for genre in GENRES:
        candidates = meta[meta.genre.astype(str).str.casefold() == genre]
        candidates = candidates.sample(frac=1, random_state=seed).reset_index(drop=True)
        accepted = []
        for row in candidates.itertuples(index=False):
            errors = inspect_audio(DATA_DIR / row.path) if check_audio else []
            if not errors:
                accepted.append(row._asdict())
            else:
                print(f"[DESCARTAT] {row.path}: {'; '.join(errors)}")
            if len(accepted) == n_per_genre:
                break
        if len(accepted) < n_per_genre:
            raise RuntimeError(f"Només hi ha {len(accepted)} àudios vàlids per a {genre}; en calen {n_per_genre}.")
        chosen.extend(accepted)

    sample = pd.DataFrame(chosen).sample(frac=1, random_state=seed).reset_index(drop=True)
    sample.to_csv(out_path, index=False)
    print(f"Mostra reduïda desada ({len(sample)} pistes): {out_path}")
    return sample


def get_valid_files(force=False, check_audio=True):
    """Retorna (files, labels, genres) EXCLUSIVAMENT de les 300 pistes del dataset reduït."""
    sample = get_balanced_sample(SAMPLE_CSV, force=force, check_audio=check_audio)
    genres = sorted(GENRES)
    gidx = {g: i for i, g in enumerate(genres)}
    files = sample["path"].tolist()
    labels = np.array([gidx[g] for g in sample["genre"]], dtype=int)
    return files, labels, genres
