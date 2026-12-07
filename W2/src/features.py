"""Extracció de característiques per frame, parametritzada i amb memòria cau.

feature = "mfcc" -> MFCC calculats de l'àudio (n_mfcc coeficients)
feature = "mel"  -> log-mel-espectrograma calculat de l'àudio (n_mels bandes)
feature = "img"  -> imatges d'espectrograma de Kaggle: cada COLUMNA (instant de temps) és un frame
Cada pista es converteix en una matriu (n_frames, dim); el BoAW funciona igual amb tots tres.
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
            S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=n_fft,
                                               hop_length=hop, n_mels=n_mels)
            m = librosa.power_to_db(S, ref=np.max)
        else:
            raise ValueError(feature)
    return m.T.astype(np.float32)


def _img_one(path, n_bins):
    from PIL import Image
    im = Image.open(path).convert("L")            # escala de grisos
    w, _ = im.size
    im = im.resize((w, n_bins))                    # reduïm l'eix de freqüència, mantenim el temps
    return (np.asarray(im, dtype=np.float32) / 255.0).T   # (n_frames=w, n_bins)


def extract_tracks(files, feature="mfcc", n_fft=2048, overlap=0.5, n_mfcc=20,
                   n_mels=None, data_dir=DATA_DIR, force=False):
    if n_mels is None:
        n_mels = {"mfcc": 128, "mel": 40, "img": 64}[feature]

    if feature == "img":   # n_fft i overlap no s'apliquen (la imatge ja està calculada)
        cache = CACHE_DIR / "features" / f"img_b{n_mels}_n{len(files)}.joblib"
        if cache.exists() and not force:
            return joblib.load(cache)
        print(f"Carregant espectrogrames (imatges) amb {n_mels} bandes...")
        tracks = Parallel(n_jobs=-1)(
            delayed(_img_one)(audio_to_image_path(f), n_mels) for f in files)
    else:
        hop = hop_from_overlap(n_fft, overlap)
        name = f"{feature}_c{n_mfcc}_m{n_mels}_fft{n_fft}_hop{hop}_n{len(files)}.joblib"
        cache = CACHE_DIR / "features" / name
        if cache.exists() and not force:
            return joblib.load(cache)
        print(f"Extraient {feature} (n_fft={n_fft}, hop={hop}, n_mfcc={n_mfcc}, n_mels={n_mels})...")
        tracks = Parallel(n_jobs=-1)(
            delayed(_one)(data_dir / f, feature, n_mfcc, n_mels, n_fft, hop) for f in files)

    cache.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tracks, cache)
    return tracks
