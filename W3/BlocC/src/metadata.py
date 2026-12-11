"""Lectura de les metadades de FMA i normalització del nom d'artista."""
import re
import unicodedata
import pandas as pd

from .config import METADATA_CANDIDATES

REQUIRED = ["track_id", "genre", "artist", "path"]


def artist_key(name):
    """Clau d'agrupació d'un artista: NFKC + minúscules + espais col·lapsats."""
    s = unicodedata.normalize("NFKC", str(name)).casefold()
    return re.sub(r"\s+", " ", s).strip()


def metadata_path():
    for p in METADATA_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "No trobo fma_subset_metadata.csv. Buscat a: "
        + ", ".join(map(str, METADATA_CANDIDATES))
        + ". Executa descarregar_dades/download_fma_subset.py."
    )


def load_metadata():
    """DataFrame amb una fila per pista i la columna extra `artist_key`."""
    df = pd.read_csv(metadata_path())
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Al CSV de metadades falten les columnes {missing}")
    if df["path"].duplicated().any():
        raise ValueError("Hi ha rutes duplicades a les metadades")
    if df["artist"].isna().any() or (df["artist"].astype(str).str.strip() == "").any():
        raise ValueError("Hi ha pistes sense artista a les metadades: no es poden agrupar per artista")
    df = df.copy()
    df["artist_key"] = df["artist"].map(artist_key)
    return df
