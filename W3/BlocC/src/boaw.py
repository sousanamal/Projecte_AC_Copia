"""Diccionari acústic (K-Means) i histogrames Bag of Audio Words."""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler


def fit_dictionary(train_tracks, k, seed=42, max_frames=300_000):
    """Ajusta StandardScaler + MiniBatchKMeans exclusivament amb frames de train."""
    frames = np.vstack(train_tracks)
    rng = np.random.default_rng(seed)
    if len(frames) > max_frames:
        frames = frames[rng.choice(len(frames), max_frames, replace=False)]
    scaler = StandardScaler().fit(frames)
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3)
    km.fit(scaler.transform(frames))
    return scaler, km


def histograms(tracks, model):
    """Converteix cada pista en un histograma normalitzat de k paraules."""
    scaler, km = model
    k = km.n_clusters
    H = np.zeros((len(tracks), k), dtype=np.float64)
    for i, t in enumerate(tracks):
        w = km.predict(scaler.transform(t))
        H[i] = np.bincount(w, minlength=k) / len(w)
    return H
