"""Executa tot W2 per a MFCC, log-mel i imatge, i al final la comparació.

Ús (des de l'arrel del repositori):
    python W2/experiments/00_run_all.py                    # sweep complet (lent) + 02 + 03 + 04
    python W2/experiments/00_run_all.py --quick            # graella petita, per provar
    python W2/experiments/00_run_all.py --sweep plots      # NO refà el sweep: només gràfiques dels CSV existents
    python W2/experiments/00_run_all.py --sweep skip       # salta el sweep (només 02, 03 i 04)
    python W2/experiments/00_run_all.py --features mfcc mel
Per a cada característica, 02 i 03 usen automàticament la millor configuració del seu sweep.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script, *args):
    cmd = [sys.executable, str(HERE / script), *args]
    print("\n>>>", " ".join(Path(c).name if c.endswith(".py") else c for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", nargs="+", default=["mfcc", "mel", "img"], choices=["mfcc", "mel", "img"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--sweep", choices=["run", "plots", "skip"], default="run")
    p.add_argument("--quick", action="store_true", help="graella petita (k=10,100; n_fft=1024,2048; solapament 50%%)")
    a = p.parse_args()

    for f in a.features:
        if a.sweep == "run":
            extra = ["--ks", "10", "100", "--n_ffts", "1024", "2048", "--overlaps", "0.5"] if a.quick else []
            run("01_sweep.py", "--feature", f, "--seeds", str(a.seeds), *extra)
        elif a.sweep == "plots":
            run("01_sweep.py", "--feature", f, "--plots-only")
        run("02_confidence.py", "--feature", f)
        run("03_classifiers.py", "--feature", f)
    run("04_compare_features.py")


if __name__ == "__main__":
    main()
