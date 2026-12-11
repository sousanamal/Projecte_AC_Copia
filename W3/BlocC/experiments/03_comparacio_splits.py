"""Comparació Random Split vs Artist Split (FMA) sobre el dataset reduït de 300 pistes.

Per a CADA estratègia es fa servir el que s'ha calibrat amb aquella mateixa partició a 02_sweep_i_models.py:
  * la millor configuració BoAW (n_fft, solapament, k) de l'escombrat SENSE K-fold de l'estratègia;
  * els millors hiperparàmetres de cada classificador de la validació creuada simple de l'estratègia.
Amb això s'entrena al TRAIN, es tria la millor combinació (característica × classificador) per accuracy de VALIDATION
i es reporta train/val/TEST. Així l'entrenament es fa per artista i també amb el split aleatori."""
import argparse
import sys
from pathlib import Path

BLOC_DIR = Path(__file__).resolve().parents[1]
if str(BLOC_DIR) not in sys.path:
    sys.path.insert(0, str(BLOC_DIR))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from src.boaw import fit_dictionary, histograms
from src.cleaning import get_balanced_sample
from src.config import FEATURES, GENRES, RESULTS_DIR, SAMPLE_CSV, SEED
import json

from src.data import artist_split_indices, random_split_indices
from src.features import extract_tracks
from src.models import CLASSIFIERS, make_classifier, make_from_params
from src.pipeline import resolve_config

OUT = RESULTS_DIR / "comparacio"


def save_split_csv(sample, split, strategy):
    rows = []
    for subset, indices in split.items():
        for row in sample.iloc[indices].itertuples(index=False):
            rows.append({
                "track_id": row.track_id,
                "path": row.path,
                "genre": row.genre,
                "artist": row.artist,
                "artist_key": row.artist_key,
                "subset": subset,
                "strategy": strategy,
            })
    pd.DataFrame(rows).to_csv(OUT / f"split_{strategy}_rep0.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-sample", action="store_true", help="reconstrueix la mostra de 300 pistes")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    sample = get_balanced_sample(SAMPLE_CSV, force=args.force_sample)

    genre_names = list(GENRES)
    y = np.array([genre_names.index(g) for g in sample.genre], dtype=int)
    artists = sample.artist_key.to_numpy()

    def best_params(strategy, feature, clf_name):
        """Millors hiperparàmetres de la CV simple (02) per a l'estratègia; si no n'hi ha, els per defecte."""
        p = RESULTS_DIR / "classifiers" / strategy / feature / "best_hyperparams.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))["models"][clf_name]["params"]
        return None

    best_rows, metric_rows = [], []
    for strategy in ("random", "artist"):
        print(f"\n=== {strategy.upper()} SPLIT ===", flush=True)
        if strategy == "random":
            split = random_split_indices(y, args.seed)
        else:
            split, _ = artist_split_indices(y, artists, args.seed)
            artist_sets = {s: set(artists[ix]) for s, ix in split.items()}
            if (artist_sets["train"] & artist_sets["val"] or
                    artist_sets["train"] & artist_sets["test"] or
                    artist_sets["val"] & artist_sets["test"]):
                raise RuntimeError("S'ha detectat un artista compartit en Artist Split.")
        save_split_csv(sample, split, strategy)

        best = None
        for feature in FEATURES:
            cfg, source = resolve_config(feature, strategy=strategy)       # configuració calibrada amb AQUESTA partició
            cfg = {**cfg, "source": str(source)}
            tracks = extract_tracks(sample.path.tolist(), feature, n_fft=cfg["n_fft"], overlap=cfg["overlap"], force=False)
            dictionary = fit_dictionary([tracks[i] for i in split["train"]], cfg["k"], seed=args.seed)
            H = histograms(tracks, dictionary)
            for clf_name in CLASSIFIERS:
                prm = best_params(strategy, feature, clf_name)
                clf = make_from_params(clf_name, prm, H.shape[1], seed=args.seed) if prm else make_classifier(clf_name, seed=args.seed)
                clf.fit(H[split["train"]], y[split["train"]])
                val_pred = clf.predict(H[split["val"]])
                val_acc = float(accuracy_score(y[split["val"]], val_pred))
                candidate = {
                    "feature": feature,
                    "classifier": clf_name,
                    "params": prm or "per defecte",
                    "config": cfg,
                    "model": clf,
                    "H": H,
                    "val_accuracy": val_acc,
                }
                if best is None or val_acc > best["val_accuracy"]:
                    best = candidate
                print(f"{feature} / {clf_name} ({prm or 'per defecte'}): validation accuracy={val_acc:.4f}")

        feature, clf_name, cfg = best["feature"], best["classifier"], best["config"]
        clf, H = best["model"], best["H"]
        best_rows.append({
            "strategy": strategy,
            "feature": feature,
            "classifier": clf_name,
            "params": best["params"],
            "n_fft": cfg["n_fft"],
            "overlap": cfg["overlap"],
            "k": cfg["k"],
            "validation_accuracy_selection": best["val_accuracy"],
        })
        for subset in ("train", "val", "test"):
            ix = split[subset]
            pred = clf.predict(H[ix])
            metric_rows.append({
                "strategy": strategy,
                "subset": subset,
                "accuracy": float(accuracy_score(y[ix], pred)),
                "n_tracks": len(ix),
            })
            if subset == "test":
                pred_df = pd.DataFrame({
                    "track_id": sample.iloc[ix].track_id.to_numpy(),
                    "path": sample.iloc[ix].path.to_numpy(),
                    "genre_true": [genre_names[i] for i in y[ix]],
                    "genre_pred": [genre_names[i] for i in pred],
                })
                pred_df.to_csv(OUT / f"prediccions_{strategy}.csv", index=False)
        print(f"Millor {strategy}: {feature} + {clf_name} (val={best['val_accuracy']:.4f})")

    pd.DataFrame(best_rows).to_csv(OUT / "millors_configuracions.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(OUT / "millors_resultats.csv", index=False)
    print(f"\nResultats de comparació desats a {OUT}")


if __name__ == "__main__":
    main()
