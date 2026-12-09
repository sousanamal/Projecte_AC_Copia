"""Neteja automàtica del subconjunt FMA, amb la MATEIXA interfície que W3/BlocA/src/cleaning.py:

    files, labels, genres = get_valid_files()

  files  : rutes relatives 'genere/000002.mp3' (les de la columna `path` del CSV de metadades)
  labels : array d'enters (índex del gènere dins de `genres`)
  genres : llista de gèneres ordenada (['hiphop', 'pop', 'rock'])

Diferències respecte a GTZAN: els fitxers són MP3 (no WAV) i no s'exigeix mono ni 22050 Hz (vegeu config.py);
la llista de pistes la dona el CSV de metadades i no el contingut de la carpeta, perquè d'allà surt també l'artista.

La validació de l'àudio es fa amb librosa, el mateix lector que utilitza el pipeline per extreure característiques.
Així es descarten també els MP3 que soundfile podria no detectar correctament però que després fallarien amb librosa.
"""
import json

import librosa
import numpy as np
from joblib import Parallel, delayed

from .config import CACHE_DIR, DATA_DIR, MAX_DURATION, MIN_DURATION, RMS_THRESHOLD, VAR_THRESHOLD
from .metadata import load_metadata, metadata_path


# Incrementa aquesta versió quan canviï el criteri o el descodificador de validació.
# Això força a reconstruir automàticament una memòria cau creada amb la validació antiga (soundfile).
VALIDATION_VERSION = 2


def inspect_audio(path):
    """Retorna la llista de motius de descart (buida => fitxer vàlid).

    Es prova de descodificar l'MP3 amb librosa, igual que es farà més endavant
    en l'extracció de característiques. Si la lectura falla, la pista es descarta.
    """
    if not path.exists():
        return ["Fitxer no trobat"]

    try:
        # sr=None conserva la freqüència original durant la comprovació.
        # mono=True aplica la conversió a mono que també farà servir el pipeline.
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


def get_valid_files(data_dir=DATA_DIR, cache_file=CACHE_DIR / "valid_files.json", force=False, check_audio=True):
    """Retorna (files, labels, genres). `files` són rutes relatives 'genere/nom.mp3'.

    check_audio=False salta la lectura de l'àudio i retorna TOTES les pistes del CSV (només per provar el split
    sense tenir l'àudio descarregat); en aquest mode no es llegeix ni s'escriu la memòria cau.
    """
    meta = load_metadata()

    if check_audio and cache_file.exists() and not force:
        d = json.loads(cache_file.read_text())
        # La versió evita reutilitzar resultats generats amb el validador antic.
        if (d.get("n_metadata") == len(meta)
                and d.get("validation_version") == VALIDATION_VERSION):
            return d["files"], np.array(d["labels"]), d["genres"]

    genres = sorted(meta["genre"].unique())
    gidx = {g: i for i, g in enumerate(genres)}

    if check_audio:
        results = Parallel(n_jobs=-1)(
            delayed(inspect_audio)(data_dir / p) for p in meta["path"]
        )
    else:
        results = [[] for _ in range(len(meta))]

    files, labels, discarded = [], [], []

    for p, g, reasons in zip(meta["path"], meta["genre"], results):
        if reasons:
            discarded.append({"file": p, "reasons": reasons})
        else:
            files.append(p)
            labels.append(gidx[g])

    for d in discarded:
        print(f"[DESCARTAT] {d['file']}: {'; '.join(d['reasons'])}")

    if discarded and all("Fitxer no trobat" in d["reasons"] for d in discarded) and len(discarded) == len(meta):
        raise FileNotFoundError(
            f"No s'ha trobat cap fitxer d'àudio a {data_dir}. "
            "Executa descarregar_dades/download_fma_subset.py"
        )

    if check_audio:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(
            {
                "validation_version": VALIDATION_VERSION,
                "n_metadata": len(meta),
                "metadata_csv": str(metadata_path()),
                "files": files,
                "labels": labels,
                "genres": genres,
                "discarded": discarded,
            },
            indent=1,
        ))

    print(
        f"Validació completada: {len(files)} àudios vàlids, "
        f"{len(discarded)} descartats."
    )

    return files, np.array(labels), genres
