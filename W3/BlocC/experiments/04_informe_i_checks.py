"""Comprovacions i informe final del Bloc C (dataset reduït de 300 pistes).

Comprova (assercions):
  * split per artista: cap artista a dos conjunts; folds de K-fold dels classificadors sense artistes compartits
    entre train i validation; el test no entra mai als folds;
  * split aleatori: quantes pistes de val/test tenen l'artista a train (la fuga que es vol mesurar).
Informe (results/comparacio/informe.md + figures/):
  * millor configuració de l'escombrat (sense K-fold) i millors classificadors (CV simple) per a cada estratègia;
  * resultats train/val/test de la millor combinació de cada estratègia (03_comparacio_splits.py) i gràfiques.

Ús (des de l'arrel del repositori):
    python W3/BlocC/experiments/04_informe_i_checks.py
"""
import sys
from pathlib import Path

BLOC_DIR = Path(__file__).resolve().parents[1]
if str(BLOC_DIR) not in sys.path:
    sys.path.insert(0, str(BLOC_DIR))

import numpy as np
import pandas as pd

from src.cleaning import get_valid_files
from src.config import FEATURES, RESULTS_DIR, STRATEGIES
from src.data import get_artists, strategy_folds, strategy_split
from src.pipeline import best_config
from src.plots import plot_comparacio_splits, plot_matrius_comparacio

OUT = RESULTS_DIR / "comparacio"


def md(df):
    """Taula markdown sense dependències externes."""
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def main():
    files, y, _ = get_valid_files()
    artists = get_artists(files)
    L = ["# Informe del Bloc C (300 pistes): split per artista vs split aleatori", ""]

    # ---------------- comprovacions ----------------
    L += ["## Comprovacions", "", "| Estratègia | Artistes compartits train/val/test | Folds amb artistes compartits | Test dins dels folds | % val amb artista a train | % test amb artista a train |",
          "|---|---|---|---|---|---|"]
    for st in STRATEGIES:
        s = strategy_split(files, y, st)
        a = {k: set(artists[v]) for k, v in s.items()}
        shared = len((a["train"] & a["val"]) | (a["train"] & a["test"]) | (a["val"] & a["test"]))
        folds = strategy_folds(files, y, st)
        bad_folds = sum(bool(set(artists[tr]) & set(artists[va])) for tr, va in folds)
        touches = sum(bool((set(tr) | set(va)) & set(s["test"])) for tr, va in folds)
        assert touches == 0, f"{st}: el test entra als folds"
        if st == "artist":
            assert shared == 0 and bad_folds == 0, "FUGA per artista al split per artista"
        lv = np.mean([x in a["train"] for x in artists[s["val"]]])
        lt = np.mean([x in a["train"] for x in artists[s["test"]]])
        L.append(f"| {st} | {shared} | {bad_folds}/{len(folds)} | no | {lv:.1%} | {lt:.1%} |")

    # ---------------- calibració ----------------
    L += ["", "## Calibració (02_sweep_i_models.py)", "",
          "Escombrat **sense K-fold** (train → validation) i classificadors amb **validació creuada simple** (5 folds).", "",
          "| Estratègia | Característica | Millor configuració (escombrat) | Millor classificador (CV) | Accuracy CV ± std |", "|---|---|---|---|---|"]
    for st in STRATEGIES:
        for f in FEATURES:
            cfg = best_config(f, st)
            p = RESULTS_DIR / "classifiers" / st / f / "metriques.csv"
            if p.exists():
                m = pd.read_csv(p).sort_values("val_acc", ascending=False).iloc[0]
                clf = f"{m.model_nom} ({m.params})"; acc = f"{m.val_acc:.3f} ± {m.val_acc_std:.3f}"
            else:
                clf, acc = "pendent", ""
            L.append(f"| {st} | {f} | {cfg or 'pendent'} | {clf} | {acc} |")

    # ---------------- comparació final ----------------
    met_p, best_p = OUT / "millors_resultats.csv", OUT / "millors_configuracions.csv"
    if met_p.exists() and best_p.exists():
        met, best = pd.read_csv(met_p), pd.read_csv(best_p)
        L += ["", "## Millor combinació de cada estratègia (03_comparacio_splits.py)", "", md(best), "",
              md(met.pivot(index="strategy", columns="subset", values="accuracy").reset_index()), ""]
        r = met.set_index(["strategy", "subset"]).accuracy
        if ("random", "test") in r and ("artist", "test") in r:
            L.append(f"- Diferència al test (random − artist): **{(r['random', 'test'] - r['artist', 'test']) * 100:+.1f} punts**. "
                     "Com més gran, més inflava l'accuracy la fuga per artista del split aleatori. Amb 45 pistes de test, "
                     f"l'error estàndard és ≈ {np.sqrt(0.6 * 0.4 / 45) * 100:.0f} punts per estratègia.")
        (OUT / "figures").mkdir(parents=True, exist_ok=True)
        plot_comparacio_splits(met, OUT / "figures" / "01_accuracy_millors_splits.png")
        preds = {s: pd.read_csv(OUT / f"prediccions_{s}.csv") for s in ("random", "artist") if (OUT / f"prediccions_{s}.csv").exists()}
        if len(preds) == 2:
            plot_matrius_comparacio(preds, OUT / "figures" / "02_matrius_confusio_millors_splits.png")
    else:
        L += ["", "_Falta executar 03_comparacio_splits.py._"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "informe.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
