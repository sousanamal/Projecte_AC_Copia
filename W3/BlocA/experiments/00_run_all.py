"""Executa tot el Bloc A per a MFCC, log-mel i imatge (SIFT), i al final la comparació.

Ordre (escombrat en dues etapes):
  1. 01_sweep --etapa 1 per a cada característica  (k fixa: finestra/solapament o paràmetres del SIFT dens;
                                                     una sola partició train/validation, SENSE K-fold)
  2. 01_sweep --etapa 2 per a les tres alhora       (k sobre les TOP_N millors de cada una + gràfica conjunta de k)
  3. 02_confidence i 03_classifiers per a cada característica (amb la millor configuració de l'escombrat)
  4. 04_compare_features

Ús (des de l'arrel del repositori):
    python W3/BlocA/experiments/00_run_all.py                    # complet
    python W3/BlocA/experiments/00_run_all.py --quick            # graelles petites, per provar
    python W3/BlocA/experiments/00_run_all.py --sweep plots      # NO refà l'escombrat: només gràfiques dels CSV
    python W3/BlocA/experiments/00_run_all.py --sweep skip       # salta l'escombrat (només 02, 03 i 04)
    python W3/BlocA/experiments/00_run_all.py --sweep etapa1     # només l'etapa 1 (per mirar-la abans de fer k)
    python W3/BlocA/experiments/00_run_all.py --features mfcc img
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import FEATURES          # noqa: E402  (mfcc, mel, img al Bloc A; mfcc, mel al Bloc C)


def run(script, *args):
    cmd = [sys.executable, str(HERE / script), *args]
    print("\n>>>", script, *args, flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    p.add_argument("--sweep", choices=["run", "etapa1", "plots", "skip"], default="run")
    p.add_argument("--quick", action="store_true",
                   help="graelles petites (finestres 512/1024 × 50/75%%, SIFT 12/16 × 16/24, k=100/300, top 2)")
    a = p.parse_args()

    q1 = ["--n_ffts", "512", "1024", "--overlaps", "0.5", "0.75", "--steps", "12", "16", "--sizes", "16", "24",
          "--k-fix", "300", "--top", "2"] if a.quick else []
    q2 = ["--ks", "100", "300", "--k-fix", "300", "--top", "2"] if a.quick else []
    if a.sweep in ("run", "etapa1"):
        for f in a.features:
            run("01_sweep.py", "--feature", f, "--etapa", "1", *q1)
        if a.sweep == "etapa1":
            return
        run("01_sweep.py", "--feature", *a.features, "--etapa", "2", *q2)
    elif a.sweep == "plots":
        run("01_sweep.py", "--feature", *a.features, "--plots-only")
    for f in a.features:
        run("02_confidence.py", "--feature", f)
        run("03_classifiers.py", "--feature", f, *(["--quick"] if a.quick else []))
    run("04_compare_features.py")


if __name__ == "__main__":
    main()
