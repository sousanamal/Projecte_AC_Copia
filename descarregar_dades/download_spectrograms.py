"""Descarrega els ESPECTROGRAMES (imatges PNG) de GTZAN a <repo>/data/images_original.

Mateix dataset de Kaggle que download_data.py (àudio). Només es guarden les imatges
`images_original/<genere>/<genere>NNNNN.png`; els CSV de característiques i l'àudio s'ignoren.

Requisits:
  pip install kaggle
  Token de Kaggle: https://www.kaggle.com/settings -> "Create New Token" -> ~/.kaggle/kaggle.json
Ús:
  python descarregar_dades/download_spectrograms.py [carpeta_sortida]
Dataset: https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/data
Nota: és el mateix zip (~1.2 GB) que el de l'àudio; si ja hi ha un .zip dins de data/, es reutilitza.
"""
import sys
import shutil
import zipfile
from pathlib import Path

DATASET = "andradaolteanu/gtzan-dataset-music-genre-classification"
REPO_ROOT = Path(__file__).resolve().parents[1]


def extract_images(archive, out):
    """Extreu només els PNG de 'images_original/' mantenint genere/fitxer.png. Retorna el nombre."""
    n = 0
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if "images_original/" in name and name.lower().endswith(".png"):
                rel = name[name.index("images_original/"):]
                target = Path(out) / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
    return n


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data"
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / "images_original"

    if img_dir.exists() and any(img_dir.rglob("*.png")):
        print(f"Les imatges ja existeixen a {img_dir}. No es descarrega res.")
        return

    archives = list(out.glob("*.zip"))
    if not archives:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(DATASET, path=out, unzip=False)  # ~1.2 GB
        archives = list(out.glob("*.zip"))

    archive = archives[0]
    n = extract_images(archive, out)
    if n == 0:
        sys.exit(f"No s'ha trobat cap imatge a {archive.name}. Revisa el dataset.")
    archive.unlink()

    genres = sorted(p.name for p in img_dir.iterdir() if p.is_dir())
    print(f"{n} espectrogrames a {img_dir}: {', '.join(genres)}")


if __name__ == "__main__":
    main()
