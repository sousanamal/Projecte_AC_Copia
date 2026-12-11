"""Executa tot el Bloc B (clustering no supervisat sobre train+validation).

Ús (des de l'arrel del repositori):
    python W3/BlocA/experiments/00_run_all.py                    # escombrat complet (lent) + 02 + 03 + 04
    python W3/BlocA/experiments/00_run_all.py --quick            # graelles petites, per provar
    python W3/BlocA/experiments/00_run_all.py --sweep plots      # NO refà l'escombrat: només gràfiques dels CSV
    python W3/BlocA/experiments/00_run_all.py --sweep skip       # salta l'escombrat (només 02, 03 i 04)
    python W3/BlocA/experiments/00_run_all.py --features mfcc img
Per a cada característica, 02 i 03 usen automàticament la millor configuració del seu escombrat.
Si un pas falla, els altres continuen i al final es llisten els que han fallat.
Per guardar el log (per si es tanca el terminal):  python ... 2>&1 | tee log_w3.txt   (PowerShell: ... 2>&1 | Tee-Object log_w3.txt)
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAILED = []


def run(script, *args):
    """Executa un script. Si falla, ho apunta i CONTINUA amb la resta (així un error a «img» no talla mfcc/mel)."""
    cmd = [sys.executable, str(HERE / script), *args]
    print("\n>>>", script, *args, flush=True)
    if subprocess.run(cmd).returncode != 0:
        FAILED.append(f"{script} {' '.join(args)}")
        print(f"[ERROR] ha fallat: {script} {' '.join(args)}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", nargs="+", default=["mfcc", "mel", "img"], choices=["mfcc", "mel", "img"])
    p.add_argument("--sweep", choices=["run", "plots", "skip"], default="run")
    p.add_argument("--quick", action="store_true", help="graella petita (n_clusters=6,10,14)")
    a = p.parse_args()

    for f in a.features:
        if a.sweep == "run":
            extra = ["--n_clusters", "6", "10", "14"] if a.quick else []
            run("01_sweep.py", "--feature", f, *extra)
        elif a.sweep == "plots":
            run("01_sweep.py", "--feature", f, "--plots-only")
        run("02_confidence.py", "--feature", f)
        run("03_classifiers.py", "--feature", f)
    run("04_compare_features.py")
    if FAILED:
        print("\n=== PASSOS QUE HAN FALLAT ===")
        print("\n".join(" - " + f for f in FAILED))
        sys.exit(1)


if __name__ == "__main__":
    main()
