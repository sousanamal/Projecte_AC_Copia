"""Executa tot el Bloc A en ordre: A1 imatge → A2 finestra/k → A3 K-fold → A4 classificadors.

    python W3/BlocA/experiments/00_run_all.py            # complet (A2 és la part lenta)
    python W3/BlocA/experiments/00_run_all.py --quick    # graelles petites, 3 folds, per provar que funciona
    python W3/BlocA/experiments/00_run_all.py --skip A1  # salta un pas (A1 A2 A3 A4)
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script, *args):
    cmd = [sys.executable, str(HERE / script), *args]
    print("\n>>>", script, *args, flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--skip", nargs="*", default=[], choices=["A1", "A2", "A3", "A4"])
    a = p.parse_args()
    q1 = ["--ks", "50", "100", "--bands", "1", "3", "--folds", "3"] if a.quick else []
    q2 = ["--ks", "100", "300", "--n_ffts", "512", "1024", "--overlaps", "0.5", "--folds", "3"] if a.quick else []
    q4 = ["--quick", "--folds", "3"] if a.quick else []
    if "A1" not in a.skip: run("01_image_patches.py", *q1)
    if "A2" not in a.skip: run("02_window_sweep.py", *q2)
    if "A3" not in a.skip: run("03_kfold_vs_single.py")
    if "A4" not in a.skip: run("04_tune_classifiers.py", *q4)


if __name__ == "__main__":
    main()
