"""Executa tota l'anàlisi final.  Des de l'arrel del repo:  python W3/BlocA/analisi_final/00_run_all.py
Sortida: W3/BlocA/analisi_final/results/{sweep,confidence,classifiers,comparison}/   (no es toca cap CSV existent)"""
import subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent
for s in ["01_sweep.py", "02_confidence.py", "03_classifiers.py", "04_comparison.py"]:
    print("\n>>>", s, flush=True)
    subprocess.run([sys.executable, str(H / s)], check=False)
