"""D12 — Partició per ARTISTA: train / validation / test (70/15/15) sense que cap artista sigui a dos conjunts.

Problema: si cançons del mateix artista són a train i a validation/test, el model pot reconèixer l'artista i no el
gènere, i l'accuracy surt inflada. GTZAN no té metadades d'artista; FMA sí (fma_subset_metadata.csv).

Què fa (des de l'arrel del repositori):
    python W3/BlocC/experiments/01_split_per_artista.py                 # neteja l'àudio, crea el split i l'informe
    python W3/BlocC/experiments/01_split_per_artista.py --force         # refà el split (canvia el test!)
    python W3/BlocC/experiments/01_split_per_artista.py --revalidate    # torna a llegir tot l'àudio (neteja)
    python W3/BlocC/experiments/01_split_per_artista.py --no-audio-check  # només metadades (prova sense àudio)

  1. Neteja (src/cleaning.py): valida cada MP3 i construeix `files/labels/genres` (format del Bloc A).
  2. Split (src/split.py): reparteix ARTISTES a train/val/test amb 70/15/15 de pistes i la mateixa proporció de gèneres.
  3. Comprova: cap artista a dos conjunts; K-fold (5) agrupat per artista sobre train+validation, també sense fuga.
  4. Quantifica el problema: quin % de pistes de val/test tindrien l'artista a train amb un split aleatori per pistes.

Sortida: W3/BlocC/results/split.json (format de W2/results/split.json: {"train": [...], "val": [...], "test": [...]})
i a W3/BlocC/results/split/: split_artistes.csv, resum_conjunts.csv, resum_folds.csv, analisi.md,
01_composicio_conjunts.png, 02_pistes_per_artista.png"""
import argparse

import _common
from _common import out_dir

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import get_valid_files
from src.config import N_FOLDS, SEED, SPLIT_FRACTIONS, SPLIT_NAMES
from src.data import OWN_SPLIT, get_artists, make_folds, make_split
from src.metadata import load_metadata
from src.split import check_no_leak

COL = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="refà results/split.json (el test canvia!)")
    p.add_argument("--revalidate", action="store_true", help="torna a validar tot l'àudio (ignora la memòria cau)")
    p.add_argument("--no-audio-check", action="store_true", help="no llegeix l'àudio: usa totes les pistes del CSV")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    out = out_dir("split")

    files, y, genres = get_valid_files(check_audio=not a.no_audio_check, force=a.revalidate)
    meta = load_metadata().set_index("path").loc[files]
    artists = get_artists(files)
    split = make_split(files, y, seed=a.seed, force=a.force)
    which = np.empty(len(files), dtype=int)
    for i, name in enumerate(SPLIT_NAMES):
        which[split[name]] = i
    sname = np.array(SPLIT_NAMES)[which]

    # --- 1) fuga per artista (comprovació dura) ---
    leaks = check_no_leak(which, artists)
    assert not leaks, f"FUGA per artista: {leaks[:5]}"

    # --- 2) taules ---
    tab = pd.DataFrame({"file": files, "track_id": meta.track_id.values, "genre": meta.genre.values,
                        "artist": meta.artist.values, "split": sname})
    tab.to_csv(out / "split_artistes.csv", index=False)
    rows = []
    for i, name in enumerate(SPLIT_NAMES):
        m = sname == name
        r = dict(conjunt=name, pistes=int(m.sum()), percent_pistes=m.mean(), objectiu=SPLIT_FRACTIONS[i],
                 artistes=len(set(artists[m])))
        for g in genres:
            r[g] = int((tab.genre[m] == g).sum())
        rows.append(r)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "resum_conjunts.csv", index=False)

    # --- 3) K-fold agrupat per artista sobre train+validation ---
    folds = make_folds(files, y, N_FOLDS)
    frows = []
    for i, (tr, va) in enumerate(folds):
        assert not (set(artists[tr]) & set(artists[va])), f"fold {i}: artistes compartits entre train i validation"
        assert not (set(tr) | set(va)) & set(split["test"]), f"fold {i}: toca el test"
        frows.append(dict(fold=i, train=len(tr), val=len(va), **{f"val_{g}": int((y[va] == j).sum()) for j, g in enumerate(genres)},
                          artistes_val=len(set(artists[va]))))
    fres = pd.DataFrame(frows)
    fres.to_csv(out / "resum_folds.csv", index=False)

    # --- 4) quantificar el problema: split aleatori per pistes (mateixes fraccions, estratificat per gènere) ---
    idx = np.arange(len(files))
    tr_r, rest = train_test_split(idx, train_size=SPLIT_FRACTIONS[0], stratify=y, random_state=a.seed)
    va_r, te_r = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=a.seed)
    a_train = set(artists[tr_r])
    leak_val = float(np.mean([x in a_train for x in artists[va_r]]))
    leak_te = float(np.mean([x in a_train for x in artists[te_r]]))

    # --- gràfiques ---
    fig, ax = plt.subplots(figsize=(7, 4.6))
    bottom = np.zeros(len(SPLIT_NAMES))
    for g in genres:
        v = res[g].values
        ax.bar(res.conjunt, v, bottom=bottom, label=g)
        bottom += v
    for i, t in enumerate(bottom):
        ax.text(i, t + 8, f"{int(t)} ({res.percent_pistes[i]:.1%} · {res.artistes[i]} artistes)", ha="center", fontsize=8)
    ax.set(ylabel="pistes", title="Composició de cada conjunt (split per artista)", ylim=(0, bottom.max() * 1.12))
    ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "01_composicio_conjunts.png", dpi=150); plt.close(fig)

    size = tab.groupby(["artist", "split"]).size().reset_index(name="n")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    bins = np.unique(np.round(np.logspace(0, np.log10(size.n.max() + 1), 12)))
    ax.hist([size[size.split == s].n for s in SPLIT_NAMES], bins=bins, stacked=True,
            color=[COL[s] for s in SPLIT_NAMES], label=list(SPLIT_NAMES))
    ax.set_xscale("log")
    ax.set(xlabel="pistes de l'artista (escala log)", ylabel="# artistes", title="Pistes per artista i conjunt")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "02_pistes_per_artista.png", dpi=150); plt.close(fig)

    # --- anàlisi automàtica ---
    n_art = len(set(artists))
    per_art = tab.groupby("artist").size()
    multi = meta.assign(a=artists).groupby("a").genre.nunique()
    dev = (res.percent_pistes - res.objectiu).abs().max()
    L = ["# Anàlisi automàtica del split per artista (FMA)", "",
         "_Xifres calculades automàticament; la interpretació va al README (D12)._", "",
         f"- Pistes: {len(files)} · artistes: {n_art} · pistes/artista: mediana {per_art.median():.0f}, màxim {per_art.max()} "
         f"({per_art.idxmax()}) · artistes amb 1 sola pista: {(per_art == 1).sum()}",
         f"- Artistes amb pistes a més d'un gènere: {(multi > 1).sum()} (es mantenen junts; cada pista conserva el seu gènere)",
         f"- Llavor: {a.seed} · fonts: " + ("només metadades (--no-audio-check)" if a.no_audio_check else "àudio validat"), "",
         "## Conjunts (objectiu 70 / 15 / 15)", "",
         "| Conjunt | Pistes | % pistes | Objectiu | Artistes | " + " | ".join(genres) + " |",
         "|---|---|---|---|---|" + "---|" * len(genres)]
    for r in res.itertuples(index=False):
        L.append(f"| {r.conjunt} | {r.pistes} | {r.percent_pistes:.1%} | {r.objectiu:.0%} | {r.artistes} | "
                 + " | ".join(str(getattr(r, g)) for g in genres) + " |")
    L += ["", f"- Desviació màxima respecte a l'objectiu: {dev*100:.2f} punts percentuals.",
          "- **Fuga per artista (train/val/test): 0 artistes compartits** (comprovat amb una asserció).", "",
          "## K-fold (5) sobre train+validation, agrupat per artista", "",
          "| Fold | Train | Val | Artistes val | " + " | ".join(f"val {g}" for g in genres) + " |",
          "|---|---|---|---|" + "---|" * len(genres)]
    for r in fres.itertuples(index=False):
        L.append(f"| {r.fold} | {r.train} | {r.val} | {r.artistes_val} | " + " | ".join(str(getattr(r, f'val_{g}')) for g in genres) + " |")
    L += ["- Cap artista és alhora al train i a la validació de cap fold (comprovat); el test no hi entra.", "",
          "## Per què cal: split aleatori per pistes (mateixes fraccions)", "",
          f"- Amb un split aleatori estratificat per gènere, **{leak_val:.1%}** de les pistes de validation i **{leak_te:.1%}** de les de "
          "test tenen un artista que també és a train. Amb el split per artista: **0%**.", "",
          "## Limitacions", "",
          "- L'agrupament és pel **nom** d'artista del CSV: col·laboracions («A & B», «A feat. B») i àlies diferents d'una mateixa "
          "persona compten com a artistes diferents i poden fer una fuga residual.",
          "- Els artistes molt grans (fins a 68 pistes) no es poden dividir: la proporció de gèneres és exacta només perquè hi ha "
          "molts artistes petits que ho compensen.",
          "- El split fixa el test per sempre: no s'ha de refer (`--force`) un cop mirat el test."]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nSplit desat a {OWN_SPLIT}\nInforme a {out}")


if __name__ == "__main__":
    main()
