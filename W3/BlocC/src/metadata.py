"""Lectura de les metadades de FMA i normalització del nom d'artista.

El CSV (fma_subset_metadata.csv) té: track_id, genre_fma, genre, artist, title, license, path.
`path` és relatiu a data/fma_subset (p. ex. 'hiphop/000002.mp3') i és l'identificador de pista a tot el
Bloc C, exactament igual que 'genere/nom.wav' és l'identificador al Bloc A."""
import re
import unicodedata

import pandas as pd

from .config import METADATA_CANDIDATES

REQUIRED = ["track_id", "genre", "artist", "path"]


def artist_key(name):
    """Clau d'agrupació d'un artista: NFKC + minúscules + espais col·lapsats.
    Així «Kellee Maize», «kellee  maize » i «Kellee Maize» (espais/majúscules diferents) són el mateix grup."""
    s = unicodedata.normalize("NFKC", str(name)).casefold()
    return re.sub(r"\s+", " ", s).strip()


def metadata_path():
    for p in METADATA_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("No trobo fma_subset_metadata.csv. Buscat a: " + ", ".join(map(str, METADATA_CANDIDATES))
                            + ". Executa descarregar_dades/download_fma_subset.py.")


def load_metadata():
    """DataFrame amb una fila per pista, en l'ordre del CSV, i la columna extra `artist_key`.
    Comprova que no falten columnes, ni artistes, ni hi ha rutes duplicades."""
    df = pd.read_csv(metadata_path())
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Al CSV de metadades falten les columnes {missing}")
    if df["path"].duplicated().any():
        raise ValueError("Hi ha rutes duplicades a les metadades")
    if df["artist"].isna().any() or (df["artist"].astype(str).str.strip() == "").any():
        # Una pista sense artista no es pot agrupar: cada una seria «el seu propi artista» i podria fer fuga.
        raise ValueError("Hi ha pistes sense artista a les metadades: no es poden agrupar per artista")
    df = df.copy()
    df["artist_key"] = df["artist"].map(artist_key)
    return df
