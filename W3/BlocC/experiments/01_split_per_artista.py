"""D12 — Partició per ARTISTA (70/15/15) sobre el dataset reduït de 300 pistes.

Ús (des de l'arrel del repositori):
    python W3/BlocC/experiments/01_split_per_artista.py
"""
import argparse
import sys
from pathlib import Path

BLOC_DIR = Path(__file__).resolve().parents[1]
if str(BLOC_DIR) not in sys.path:
    sys.path.insert(0, str(BLOC_DIR))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import get_balanced_sample, get_valid_files
from src.config import N_FOLDS, SAMPLE_CSV, SEED, SPLIT_FRACTIONS, SPLIT_NAMES, out_dir
from src.data import OWN_SPLIT, get_artists, make_folds, make_split
from src.plots import plot_artist_track_distribution, plot_split_composition
from src.split import check_no_leak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="reconstrueix sample_300.csv i results/split.json")
    p.add_argument("--no-audio-check", action="store_true", help="només metadades (sense llegir MP3)")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    out = out_dir("split")

    files, y, genres = get_valid_files(force=a.force, check_audio=not a.no_audio_check)
    sample = get_balanced_sample(SAMPLE_CSV).set_index("path").loc[files]
    artists = get_artists(files)
    split = make_split(files, y, seed=a.seed, force=a.force)

    which = np.empty(len(files), dtype=int)
    for i, name in enumerate(SPLIT_NAMES):
        which[split[name]] = i
    sname = np.array(SPLIT_NAMES)[which]

    leaks = check_no_leak(which, artists)
    assert not leaks, f"FUGA per artista: {leaks[:5]}"

    tab = pd.DataFrame({
        "file": files,
        "track_id": sample.track_id.values,
        "genre": sample.genre.values,
        "artist": sample.artist.values,
        "split": sname,
    })
    tab.to_csv(out / "split_artistes.csv", index=False)

    rows = []
    for i, name in enumerate(SPLIT_NAMES):
        m = sname == name
        r = dict(
            conjunt=name,
            pistes=int(m.sum()),
            percent_pistes=m.mean(),
            objectiu=SPLIT_FRACTIONS[i],
            artistes=len(set(artists[m])),
        )
        for g in genres:
            r[g] = int((tab.genre[m] == g).sum())
        rows.append(r)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "resum_conjunts.csv", index=False)

    folds = make_folds(files, y, N_FOLDS)
    frows = []
    for i, (tr, va) in enumerate(folds):
        assert not (set(artists[tr]) & set(artists[va])), f"fold {i}: artistes compartits"
        assert not (set(tr) | set(va)) & set(split["test"]), f"fold {i}: toca el test"
        frows.append(dict(
            fold=i,
            train=len(tr),
            val=len(va),
            **{f"val_{g}": int((y[va] == j).sum()) for j, g in enumerate(genres)},
            artistes_val=len(set(artists[va])),
        ))
    fres = pd.DataFrame(frows)
    fres.to_csv(out / "resum_folds.csv", index=False)

    idx = np.arange(len(files))
    tr_r, rest = train_test_split(idx, train_size=SPLIT_FRACTIONS[0], stratify=y, random_state=a.seed)
    va_r, te_r = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=a.seed)
    a_train = set(artists[tr_r])
    leak_val = float(np.mean([x in a_train for x in artists[va_r]]))
    leak_te = float(np.mean([x in a_train for x in artists[te_r]]))

    plot_split_composition(res, genres, out / "01_composicio_conjunts.png")
    plot_artist_track_distribution(tab, SPLIT_NAMES, out / "02_pistes_per_artista.png")

    L = [
        "# Anàlisi automàtica del split per artista (dataset reduït de 300 pistes)",
        "",
        f"- Pistes: {len(files)} · artistes: {len(set(artists))} · llavor: {a.seed}",
        f"- **Fuga per artista (train/val/test): 0 artistes compartits**.",
        f"- Amb split aleatori estratificat: **{leak_val:.1%}** de val i **{leak_te:.1%}** de test tindrien artista vist a train.",
    ]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nSplit desat a {OWN_SPLIT}\nInforme a {out}")


if __name__ == "__main__":
    main()
