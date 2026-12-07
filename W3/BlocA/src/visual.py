"""Processament d'imatge «per patrons»: descriptors locals (SIFT dens o patches) + vocabulari visual.

A diferència de W2 (cada COLUMNA de la imatge = un frame), aquí es busquen PATRONS 2D locals
(línies d'harmònics, atacs verticals, textures...) en tota la imatge. El vocabulari visual es
construeix amb K-Means sobre els descriptors del train de cada fold (mateix mètode que el BoAW).
Opcionalment l'histograma es calcula per BANDES de freqüència (la posició vertical importa en un espectrograma).
"""
import joblib
import numpy as np
from joblib import Parallel, delayed
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from .config import CACHE_DIR, IMAGES_DIR
from .features import audio_to_image_path

try:
    import cv2
except ImportError:  # SIFT no disponible: només «patch»
    cv2 = None

STD_SIZE = (432, 288)   # (ample, alt) estàndard després de retallar


def load_gray(path, crop=(0, 0, 0, 0), size=STD_SIZE):
    """crop = (esquerra, dalt, dreta, baix) en píxels; elimina marges/eixos si n'hi ha."""
    im = Image.open(path).convert("L")
    w, h = im.size
    l, t, r, b = crop
    im = im.crop((l, t, w - r, h - b)).resize(size, Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def _grid(shape, size, step):
    H, W = shape
    return [(x, y) for y in range(size // 2, H - size // 2 + 1, step)
            for x in range(size // 2, W - size // 2 + 1, step)]


def dense_sift(gray, step=16, sizes=(16,)):
    sift = cv2.SIFT_create()
    kps = [cv2.KeyPoint(x=float(x), y=float(y), size=float(s))
           for s in sizes for (x, y) in _grid(gray.shape, s, step)]
    kps, des = sift.compute(gray, kps)
    ys = np.array([k.pt[1] for k in kps], dtype=np.float32) / gray.shape[0]
    return des.astype(np.float32), ys


def dense_patches(gray, size=16, step=16):
    g = gray.astype(np.float32) / 255.0
    win = sliding_window_view(g, (size, size))[::step, ::step]
    ny, nx = win.shape[:2]
    P = win.reshape(ny * nx, -1).copy()
    P -= P.mean(1, keepdims=True)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 0.2      # el +0.2 evita amplificar zones planes (silenci)
    ys = np.repeat((np.arange(ny) * step + size / 2) / g.shape[0], nx).astype(np.float32)
    return P.astype(np.float32), ys


def _one(path, desc, step, sizes, crop):
    g = load_gray(path, crop)
    return dense_sift(g, step, sizes) if desc == "sift" else dense_patches(g, sizes[0], step)


def extract_visual(files, desc="sift", step=16, sizes=(16,), crop=(0, 0, 0, 0), force=False):
    """Retorna llista de (descriptors (n,d), y_normalitzada (n,)) per pista. Amb memòria cau."""
    if desc == "sift" and cv2 is None:
        raise RuntimeError("Cal opencv-python per a SIFT (pip install opencv-python)")
    tag = f"{desc}_st{step}_sz{'-'.join(map(str, sizes))}_cr{'-'.join(map(str, crop))}_n{len(files)}"
    cache = CACHE_DIR / "features" / f"vis_{tag}.joblib"
    if cache.exists() and not force:
        return joblib.load(cache)
    print(f"Extraient descriptors {desc} (step={step}, sizes={sizes}, crop={crop})...")
    items = Parallel(n_jobs=-1)(delayed(_one)(audio_to_image_path(f, IMAGES_DIR), desc, step, sizes, crop)
                                for f in files)
    cache.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(items, cache)
    return items


def fit_vocab(train_items, k, seed=42, max_desc=300_000):
    D = np.vstack([d for d, _ in train_items])
    if len(D) > max_desc:
        D = D[np.random.default_rng(seed).choice(len(D), max_desc, replace=False)]
    return MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3).fit(D)


def bovw_hist(items, km, bands=1):
    """Histograma de paraules visuals, normalitzat dins de cada banda de freqüència (bands=1: global)."""
    k = km.n_clusters
    H = np.zeros((len(items), k * bands))
    for i, (d, ys) in enumerate(items):
        w = km.predict(d)
        b = np.minimum((ys * bands).astype(int), bands - 1)
        h = np.bincount(w + k * b, minlength=k * bands).reshape(bands, k).astype(float)
        h /= np.maximum(h.sum(1, keepdims=True), 1)
        H[i] = h.ravel()
    return H
