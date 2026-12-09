"""Executa tot el Bloc A per a MFCC, log-mel i imatge (SIFT), i al final la comparació.

Ús (des de l'arrel del repositori):
    python W3/BlocA/experiments/00_run_all.py                    # escombrat complet (lent) + 02 + 03 + 04
    python W3/BlocA/experiments/00_run_all.py --quick            # graelles petites, per provar
    python W3/BlocA/experiments/00_run_all.py --sweep plots      # NO refà l'escombrat: només gràfiques dels CSV
    python W3/BlocA/experiments/00_run_all.py --sweep skip       # salta l'escombrat (només 02, 03 i 04)
    python W3/BlocA/experiments/00_run_all.py --features mfcc img
Per a cada característica, 02 i 03 usen automàticament la millor configuració del seu escombrat.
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
    p.add_argument("--features", nargs="+", default=["mfcc", "mel", "img"], choices=["mfcc", "mel", "img"])
    p.add_argument("--sweep", choices=["run", "plots", "skip"], default="run")
    p.add_argument("--quick", action="store_true", help="graella petita (k=100,300; n_fft=512,1024; solapament 50%%; 3 folds)")
    a = p.parse_args()

    for f in a.features:
        if a.sweep == "run":
            extra = (["--ks", "100", "300"] + ([] if f == "img" else ["--n_ffts", "512", "1024", "--overlaps", "0.5"]) + ["--folds", "3"]) if a.quick else []
            run("01_sweep.py", "--feature", f, *extra)
        elif a.sweep == "plots":
            run("01_sweep.py", "--feature", f, "--plots-only")
        run("02_confidence.py", "--feature", f)
        run("03_classifiers.py", "--feature", f, *(["--quick"] if a.quick else []))
    run("04_compare_features.py")


if __name__ == "__main__":
    main()
