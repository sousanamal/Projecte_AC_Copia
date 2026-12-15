"""Neteja automàtica del dataset (mateixa lògica que boaw_pipeline.py, amb memòria cau)."""
import json
import numpy as np
import soundfile as sf
from .config import (DATA_DIR, CACHE_DIR, SR, EXPECTED_CHANNELS, MIN_DURATION,
                     MAX_DURATION, RMS_THRESHOLD, VAR_THRESHOLD)


def inspect_audio(wav_path):
    """Retorna la llista de motius de descart (buida => fitxer vàlid)."""
    try:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    except Exception as e:
        return [f"Error de lectura/decodificació: {e}"]

    reasons = []
    n, ch = audio.shape
    dur = n / sr if sr > 0 else 0
    if n == 0:
        reasons.append("Sense mostres")
    elif not (MIN_DURATION <= dur <= MAX_DURATION):
        reasons.append(f"Durada anormal: {dur:.2f} s")
    if sr != SR:
        reasons.append(f"Freqüència de mostreig incorrecta: {sr}")
    if ch != EXPECTED_CHANNELS:
        reasons.append(f"Canals incorrectes: {ch}")
    if not np.isfinite(audio).all():
        reasons.append("NaN o Inf")
    elif n > 0:
        if np.sqrt(np.mean(audio ** 2)) < RMS_THRESHOLD:
            reasons.append("Senyal silenciós")
        if np.var(audio) < VAR_THRESHOLD:
            reasons.append("Senyal constant")
    return reasons


def get_valid_files(data_dir=DATA_DIR, cache_file=CACHE_DIR / "valid_files.json", force=False):
    """Retorna (files, labels, genres). `files` són rutes relatives 'genere/nom.wav'."""
    if cache_file.exists() and not force:
        d = json.loads(cache_file.read_text())
        return d["files"], np.array(d["labels"]), d["genres"]

    genres = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    files, labels, discarded = [], [], []
    for gi, g in enumerate(genres):
        for p in sorted((data_dir / g).glob("*.wav")):
            reasons = inspect_audio(p)
            if reasons:
                discarded.append({"file": f"{g}/{p.name}", "reasons": reasons})
            else:
                files.append(f"{g}/{p.name}")
                labels.append(gi)

    for d in discarded:
        print(f"[DESCARTAT] {d['file']}: {'; '.join(d['reasons'])}")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(
        {"files": files, "labels": labels, "genres": genres, "discarded": discarded}, indent=1))
    return files, np.array(labels), genres
