"""Ajuda: mostra una imatge d'espectrograma i els punts SIFT que s'usarien (SIFT_MODE a src/config.py; en mode dens,
el step/size de la millor configuració de l'escombrat si ja existeix, o els de config.py), per comprovar marges/eixos
i si els punts tenen sentit.
Si hi ha marges, ajusteu IMAGE_CROP a src/config.py.

    python W3/BlocA/experiments/inspect_image.py
Sortida: W3/BlocA/results/sweep/img/exemple_imatge.png
"""
import _common
from _common import out_dir

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.cleaning import get_valid_files
from src.config import IMAGE_CROP, SIFT_MODE
from src.features import audio_to_image_path, sift_descriptors
from src.pipeline import best_config

files, _, _ = get_valid_files()
raw = Image.open(audio_to_image_path(files[0]))
w, h = raw.size
l, t, r, b = IMAGE_CROP
gray = np.asarray(raw.convert("L").crop((l, t, w - r, h - b)))
b = best_config("img") or {}
kps, des = sift_descriptors(gray, step=b.get("sift_step"), size=b.get("sift_size"))   # mateixa funció que l'extracció real

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].imshow(raw); ax[0].set_title(f"original {w}×{h}")
ax[1].imshow(gray, cmap="gray")
ax[1].scatter([k.pt[0] for k in kps], [k.pt[1] for k in kps], s=[max(2, k.size) for k in kps],
              facecolors="none", edgecolors="r", linewidths=.5)
ax[1].set_title(f"mode={SIFT_MODE} · step={b.get('sift_step', 'config')}, size={b.get('sift_size', 'config')} · retall {IMAGE_CROP} · {len(kps)} punts")
fig.tight_layout(); fig.savefig(out_dir("sweep", "img") / "exemple_imatge.png", dpi=130)
print(f"{len(kps)} punts per imatge. Desat a", out_dir("sweep", "img") / "exemple_imatge.png")
