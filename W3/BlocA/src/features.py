"""Extracció de característiques per frame, parametritzada i amb memòria cau.

feature = "mfcc" -> MFCC calculats de l'àudio
feature = "mel"  -> log-mel-espectrograma calculat de l'àudio
feature = "img"  -> NOU (W3): imatge d'espectrograma de Kaggle on, en lloc de llegir-la per COLUMNES
                    (W2), s'hi busquen PATRONS 2D amb descriptors SIFT densos.
Cada pista es converteix en una matriu (n_frames, dim). A l'àudio un «frame» és un tall de temps;
a la imatge un «frame» és un descriptor SIFT (un petit tros 2D de l'espectrograma). El BoAW
(K-Means + histograma) funciona exactament igual amb els tres.
"""
import warnings
import joblib
import librosa
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from .config import (CACHE_DIR, DATA_DIR, IMAGES_DIR, SR, SIFT_STEP, SIFT_SIZE, IMAGE_CROP)

try:
    import cv2                      # només cal per a la característica "img"
except ImportError:
    cv2 = None


def hop_from_overlap(n_fft, overlap):
    """overlap=0.5 -> el hop és la meitat de la finestra."""
    return max(1, int(round(n_fft * (1.0 - overlap))))


def default_n_mels(feature, n_fft):
    """Amb finestres curtes hi ha pocs bins de freqüència (n_fft/2+1), així que limitem les bandes mel
    per no tenir filtres buits: n_fft=512 -> 128 (com a W2), n_fft=256 -> 64."""
    if feature == "mel":
        return 40
    return int(min(128, n_fft // 4))


def audio_to_image_path(rel, images_dir=IMAGES_DIR):
    """'blues/blues.00000.wav' -> images_dir/blues/blues00000.png"""
    genre, name = rel.split("/")
    return images_dir / genre / (name[:-4].replace(".", "") + ".png")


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


def _sift_one(path, step, size, crop):
    """Descriptors SIFT densos d'UNA imatge -> matriu (n_punts, 128).
    Es col·loca una graella regular de punts i SIFT descriu el voltant de cada punt (orientació de
    gradients): així es capten línies d'harmònics, atacs verticals, textures..."""
    im = Image.open(path).convert("L")                  # escala de grisos
    w, h = im.size
    l, t, r, b = crop
    gray = np.asarray(im.crop((l, t, w - r, h - b)), dtype=np.uint8)
    H, W = gray.shape
    kps = [cv2.KeyPoint(x=float(x), y=float(y), size=float(size))
           for y in range(size // 2, H - size // 2 + 1, step)
           for x in range(size // 2, W - size // 2 + 1, step)]
    _, des = cv2.SIFT_create().compute(gray, kps)
    return des.astype(np.float32)


def extract_tracks(files, feature="mfcc", n_fft=2048, overlap=0.5, n_mfcc=20,
                   n_mels=None, data_dir=DATA_DIR, force=False):
    """Retorna una llista (una entrada per pista) de matrius (n_frames, dim). Amb memòria cau en disc."""
    if feature == "img":
        if cv2 is None:
            raise RuntimeError("Cal opencv-python per a la característica 'img' (pip install opencv-python)")
        name = f"img_sift_st{SIFT_STEP}_sz{SIFT_SIZE}_cr{'-'.join(map(str, IMAGE_CROP))}_n{len(files)}.joblib"
        cache = CACHE_DIR / "features" / name
        if cache.exists() and not force:
            return joblib.load(cache)
        print(f"Extraient descriptors SIFT de les imatges (step={SIFT_STEP}, size={SIFT_SIZE})...")
        tracks = Parallel(n_jobs=-1)(delayed(_sift_one)(audio_to_image_path(f), SIFT_STEP, SIFT_SIZE, IMAGE_CROP)
                                     for f in files)
    else:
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
