from PIL import Image
import numpy as np
im = Image.open("data/images_original/blues/jazz00000.png")
print(im.size, im.mode)                  # mida i RGB / RGBA
a = np.asarray(im.convert("L")).astype(float)
print("columnes constants:", np.where(a.std(axis=0) < 1)[0][[0, -1]] if (a.std(axis=0) < 1).any() else "cap")
print("files constants:", (a.std(axis=1) < 1).sum())