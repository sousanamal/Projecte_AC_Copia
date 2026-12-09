"""Ajuda: mostra una imatge d'espectrograma i la graella de punts SIFT, per comprovar si hi ha marges/eixos.
Si en té, ajusteu IMAGE_CROP a src/config.py i torneu a executar l'escombrat de «img».

    python W3/BlocA/experiments/inspect_image.py
Sortida: W3/BlocA/results/sweep/img/exemple_imatge.png
"""
import _common
from _common import out_dir

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.cleaning import get_valid_files
from src.config import IMAGE_CROP, SIFT_SIZE, SIFT_STEP
from src.features import audio_to_image_path

files, _, _ = get_valid_files()
raw = Image.open(audio_to_image_path(files[0]))
w, h = raw.size
l, t, r, b = IMAGE_CROP
gray = np.asarray(raw.convert("L").crop((l, t, w - r, h - b)))
H, W = gray.shape
pts = [(x, y) for y in range(SIFT_SIZE // 2, H - SIFT_SIZE // 2 + 1, SIFT_STEP)
       for x in range(SIFT_SIZE // 2, W - SIFT_SIZE // 2 + 1, SIFT_STEP)]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].imshow(raw); ax[0].set_title(f"original {w}×{h}")
ax[1].imshow(gray, cmap="gray"); ax[1].scatter([x for x, _ in pts], [y for _, y in pts], s=4, c="r")
ax[1].set_title(f"gris + retall {IMAGE_CROP} + graella SIFT ({len(pts)} punts)")
fig.tight_layout(); fig.savefig(out_dir("sweep", "img") / "exemple_imatge.png", dpi=130)
print("Desat a", out_dir("sweep", "img") / "exemple_imatge.png")
