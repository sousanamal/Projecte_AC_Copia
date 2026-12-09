"""Extracció de característiques per frame, parametritzada i amb memòria cau (Bloc C).

Idèntica a W3/BlocA/src/features.py per a "mfcc" i "mel" (llegeixen l'àudio amb librosa, que també decodifica MP3
i el remostreja a SR i el converteix a mono). La característica "img" (SIFT) NO existeix aquí: FMA no porta
espectrogrames en imatge.

feature = "mfcc" -> MFCC calculats de l'àudio
feature = "mel"  -> log-mel-espectrograma calculat de l'àudio
Cada pista es converteix en una matriu (n_frames, dim); el BoAW (K-Means + histograma) la tracta igual que al Bloc A."""
import warnings
import joblib
import librosa
import numpy as np
from joblib import Parallel, delayed
from .config import CACHE_DIR, DATA_DIR, SR


def hop_from_overlap(n_fft, overlap):
    """overlap=0.5 -> el hop és la meitat de la finestra."""
    return max(1, int(round(n_fft * (1.0 - overlap))))


def default_n_mels(feature, n_fft):
    """Amb finestres curtes hi ha pocs bins de freqüència (n_fft/2+1), així que limitem les bandes mel
    per no tenir filtres buits: n_fft=512 -> 128, n_fft=256 -> 64 (com al Bloc A)."""
    if feature == "mel":
        return 40
    return int(min(128, n_fft // 4))


def _audio_one(path, feature, n_mfcc, n_mels, n_fft, hop):
    """Característiques d'UNA pista d'àudio -> matriu (n_frames, dim)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(path, sr=SR, duration=30.0)
        if feature == "mfcc":
            m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
        elif feature == "mel":
            S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
            m = librosa.power_to_db(S, ref=np.max)
        else:
            raise ValueError(feature)
    return m.T.astype(np.float32)


def extract_tracks(files, feature="mfcc", n_fft=2048, overlap=0.5, n_mfcc=20,
                   n_mels=None, data_dir=DATA_DIR, force=False):
    """Retorna una llista (una entrada per pista) de matrius (n_frames, dim). Amb memòria cau en disc."""
    if feature not in ("mfcc", "mel"):
        raise ValueError(f"Bloc C només té 'mfcc' i 'mel' (FMA no té imatges d'espectrograma); s'ha demanat '{feature}'")
    if n_mels is None:
        n_mels = default_n_mels(feature, n_fft)
    hop = hop_from_overlap(n_fft, overlap)
    name = f"{feature}_c{n_mfcc}_m{n_mels}_fft{n_fft}_hop{hop}_n{len(files)}.joblib"
    cache = CACHE_DIR / "features" / name
    if cache.exists() and not force:
        return joblib.load(cache)
    print(f"Extraient {feature} (n_fft={n_fft}, hop={hop}, n_mfcc={n_mfcc}, n_mels={n_mels})...")
    tracks = Parallel(n_jobs=-1)(
        delayed(_audio_one)(data_dir / f, feature, n_mfcc, n_mels, n_fft, hop) for f in files)
    cache.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tracks, cache)
    return tracks
