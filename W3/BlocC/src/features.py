"""Extracció de característiques per frame (MFCC i Log-mel) amb memòria cau."""
import warnings
import joblib
import librosa
import numpy as np
from joblib import Parallel, delayed
from .config import CACHE_DIR, DATA_DIR, FEATURES, SR


def hop_from_overlap(n_fft, overlap):
    return max(1, int(round(n_fft * (1.0 - overlap))))


def default_n_mels(feature, n_fft):
    if feature == "mel":
        return 40
    return int(min(128, n_fft // 4))


def _audio_one(path, feature, n_mfcc, n_mels, n_fft, hop):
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


def extract_tracks(files, feature="mfcc", n_fft=512, overlap=0.5, n_mfcc=20,
                   n_mels=None, data_dir=DATA_DIR, force=False):
    """Retorna una llista de matrius (n_frames, dim) per pista (amb memòria cau en disc)."""
    if feature not in FEATURES:
        raise ValueError(f"Bloc C només admet {FEATURES}; s'ha demanat '{feature}'")
    if n_mels is None:
        n_mels = default_n_mels(feature, n_fft)
    hop = hop_from_overlap(n_fft, overlap)
    name = f"{feature}_c{n_mfcc}_m{n_mels}_fft{n_fft}_hop{hop}_n{len(files)}.joblib"
    cache = CACHE_DIR / "features" / name
    if cache.exists() and not force:
        return joblib.load(cache)
    print(f"Extraient {feature} per a {len(files)} pistes (n_fft={n_fft}, hop={hop}, n_mfcc={n_mfcc}, n_mels={n_mels})...")
    tracks = Parallel(n_jobs=-1)(
        delayed(_audio_one)(data_dir / f, feature, n_mfcc, n_mels, n_fft, hop) for f in files
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tracks, cache)
    return tracks
