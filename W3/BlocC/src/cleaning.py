"""Neteja automàtica del subconjunt FMA, amb la MATEIXA interfície que W3/BlocA/src/cleaning.py:

    files, labels, genres = get_valid_files()

  files  : rutes relatives 'genere/000002.mp3' (les de la columna `path` del CSV de metadades)
  labels : array d'enters (índex del gènere dins de `genres`)
  genres : llista de gèneres ordenada (['hiphop', 'pop', 'rock'])

Diferències respecte a GTZAN: els fitxers són MP3 (no WAV) i no s'exigeix mono ni 22050 Hz (vegeu config.py);
la llista de pistes la dona el CSV de metadades i no el contingut de la carpeta, perquè d'allà surt també l'artista."""
import json

import numpy as np
import soundfile as sf
from joblib import Parallel, delayed

from .config import CACHE_DIR, DATA_DIR, MAX_DURATION, MIN_DURATION, RMS_THRESHOLD, VAR_THRESHOLD
from .metadata import load_metadata, metadata_path


def inspect_audio(path):
    """Retorna la llista de motius de descart (buida => fitxer vàlid)."""
    if not path.exists():
        return ["Fitxer no trobat"]
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:
        return [f"Error de lectura/decodificació: {e}"]
    reasons = []
    n = audio.shape[0]
    dur = n / sr if sr > 0 else 0
    if n == 0:
        return ["Sense mostres"]
    if not (MIN_DURATION <= dur <= MAX_DURATION):
        reasons.append(f"Durada anormal: {dur:.2f} s")
    if not np.isfinite(audio).all():
        reasons.append("NaN o Inf")
    else:
        mono = audio.mean(axis=1)                       # es jutja el senyal ja mesclat a mono, com el que llegirà librosa
        if np.sqrt(np.mean(mono ** 2)) < RMS_THRESHOLD:
            reasons.append("Senyal silenciós")
        if np.var(mono) < VAR_THRESHOLD:
            reasons.append("Senyal constant")
    return reasons


def get_valid_files(data_dir=DATA_DIR, cache_file=CACHE_DIR / "valid_files.json", force=False, check_audio=True):
    """Retorna (files, labels, genres). `files` són rutes relatives 'genere/nom.mp3'.

    check_audio=False salta la lectura de l'àudio i retorna TOTES les pistes del CSV (només per provar el split
    sense tenir l'àudio descarregat); en aquest mode no es llegeix ni s'escriu la memòria cau."""
    meta = load_metadata()
    if check_audio and cache_file.exists() and not force:
        d = json.loads(cache_file.read_text())
        if d.get("n_metadata") == len(meta):                      # si el CSV ha canviat, es torna a validar
            return d["files"], np.array(d["labels"]), d["genres"]
    genres = sorted(meta["genre"].unique())
    gidx = {g: i for i, g in enumerate(genres)}

    if check_audio:
        results = Parallel(n_jobs=-1)(delayed(inspect_audio)(data_dir / p) for p in meta["path"])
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
        raise FileNotFoundError(f"No s'ha trobat cap fitxer d'àudio a {data_dir}. "
                                "Executa descarregar_dades/download_fma_subset.py")
    if check_audio:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(
            {"n_metadata": len(meta), "metadata_csv": str(metadata_path()),
             "files": files, "labels": labels, "genres": genres, "discarded": discarded}, indent=1))
    return files, np.array(labels), genres
