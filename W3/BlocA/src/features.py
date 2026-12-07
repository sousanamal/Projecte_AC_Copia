"""Extracció de característiques per frame (àudio) amb memòria cau.

feature = "mfcc"    -> MFCC de l'àudio
feature = "mel"     -> log-mel-espectrograma de l'àudio
feature = "imgcols" -> BASELINE de W2: cada columna de la imatge d'espectrograma és un frame
(El processament d'imatge «per patrons» —SIFT / patches— és a visual.py.)
"""
import warnings
import joblib
import librosa
import numpy as np
from joblib import Parallel, delayed
from .config import CACHE_DIR, DATA_DIR, IMAGES_DIR, SR


def hop_from_overlap(n_fft, overlap):
    """overlap=0.5 -> el hop és la meitat de la finestra."""
    return max(1, int(round(n_fft * (1.0 - overlap))))


def default_n_mels(feature, n_fft):
    """Amb finestres curtes hi ha pocs bins freqüencials (n_fft/2+1): limitem les bandes mel
    perquè no hi hagi filtres buits. n_fft=512 -> 128 (igual que a W2); n_fft=256 -> 64."""
    if feature == "mel":
        return 40
    if feature == "imgcols":
        return 64
    return int(min(128, n_fft // 4))


def audio_to_image_path(rel, images_dir=IMAGES_DIR):
    """'blues/blues.00000.wav' -> images_dir/blues/blues00000.png"""
    genre, name = rel.split("/")
    return images_dir / genre / (name[:-4].replace(".", "") + ".png")


def _one(path, feature, n_mfcc, n_mels, n_fft, hop):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(path, sr=SR, duration=30.0)
        if feature == "mfcc":
            m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=n_mfcc, n_fft=n_fft,
                                     hop_length=hop, n_mels=n_mels)
        elif feature == "mel":
            S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
            m = librosa.power_to_db(S, ref=np.max)
        else:
            raise ValueError(feature)
    return m.T.astype(np.float32)


def _img_cols_one(path, n_bins):
    from PIL import Image
    im = Image.open(path).convert("L")
    w, _ = im.size
    im = im.resize((w, n_bins))
    return (np.asarray(im, dtype=np.float32) / 255.0).T      # (n_frames=w, n_bins)


def extract_tracks(files, feature="mfcc", n_fft=2048, overlap=0.5, n_mfcc=20,
                   n_mels=None, data_dir=DATA_DIR, force=False):
    if n_mels is None:
        n_mels = default_n_mels(feature, n_fft)
    if feature == "imgcols":
        cache = CACHE_DIR / "features" / f"imgcols_b{n_mels}_n{len(files)}.joblib"
        if cache.exists() and not force:
            return joblib.load(cache)
        print(f"Carregant espectrogrames (columnes) amb {n_mels} bandes...")
        tracks = Parallel(n_jobs=-1)(delayed(_img_cols_one)(audio_to_image_path(f), n_mels) for f in files)
    else:
        hop = hop_from_overlap(n_fft, overlap)
        cache = CACHE_DIR / "features" / f"{feature}_c{n_mfcc}_m{n_mels}_fft{n_fft}_hop{hop}_n{len(files)}.joblib"
        if cache.exists() and not force:
            return joblib.load(cache)
        print(f"Extraient {feature} (n_fft={n_fft}, hop={hop}, n_mfcc={n_mfcc}, n_mels={n_mels})...")
        tracks = Parallel(n_jobs=-1)(
            delayed(_one)(data_dir / f, feature, n_mfcc, n_mels, n_fft, hop) for f in files)
    cache.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tracks, cache)
    return tracks
