"""Punt d'entrada únic per executar el Bloc C exclusivament amb el dataset reduït (300 pistes).

  01_split_per_artista.py  -> split per artista (results/split.json)
  02_sweep_i_models.py     -> per a split per artista I split aleatori: escombrat SENSE K-fold (k fixa -> finestra;
                              després k sobre les 5 millors) + classificadors amb validació creuada simple (sense imbricat)
  03_comparacio_splits.py  -> millor combinació de cada estratègia, avaluada a train/val/test
  04_informe_i_checks.py   -> comprovacions de fuga i informe (results/comparacio/informe.md)"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

BLOC_DIR = Path(__file__).resolve().parent
EXP_DIR = BLOC_DIR / "experiments"


def run_step(script_name, *args):
    script_path = EXP_DIR / script_name
    cmd = [sys.executable, str(script_path), *args]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BLOC_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    print(f"\n{'='*60}\n>>> EXECUTANT: {script_name} {' '.join(args)}\n{'='*60}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description="Orquestrador del Bloc C (Dataset reduït de 300 pistes)")
    parser.add_argument(
        "--pas",
        choices=["tot", "split", "sweep", "comparacio", "verificacio"],
        default="tot",
        help="Quina fase del Bloc C vols executar",
    )
    parser.add_argument("--quick", action="store_true", help="Graelles reduïdes per a proves ràpides")
    parser.add_argument("--force", action="store_true", help="Força el recàlcul de splits i de la mostra")
    args = parser.parse_args()

    if args.pas in ("tot", "split"):
        split_args = ["--force"] if args.force else []
        run_step("01_split_per_artista.py", *split_args)

    if args.pas in ("tot", "sweep"):
        sweep_args = ["--quick"] if args.quick else []
        run_step("02_sweep_i_models.py", *sweep_args)

    if args.pas in ("tot", "comparacio"):
        comp_args = ["--force-sample"] if args.force else []
        run_step("03_comparacio_splits.py", *comp_args)

    if args.pas in ("tot", "comparacio", "verificacio"):
        run_step("04_informe_i_checks.py")

    print("\nPipeline del Bloc C (dataset reduït de 300 pistes) finalitzat correctament.")


if __name__ == "__main__":
    main()