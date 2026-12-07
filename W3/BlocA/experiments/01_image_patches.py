"""A1 — Imatge d'espectrograma: patrons 2D locals (SIFT dens / patches) en lloc de columnes.

Compara, amb el MATEIX K-fold i classificador (Random Forest):
  * baseline W2: cada columna de la imatge = un frame (feature «imgcols»)
  * SIFT dens + vocabulari visual (K-Means sobre els descriptors del train de cada fold)
  * patches 2D + vocabulari visual
  * histograma global (bands=1) o per BANDES de freqüència (bands=3)

Ús (des de l'arrel del repositori):
    python W3/BlocA/experiments/01_image_patches.py
    python W3/BlocA/experiments/01_image_patches.py --descriptors sift patch --ks 100 300 1000 --bands 1 3
    python W3/BlocA/experiments/01_image_patches.py --crop 54 35 35 36     # retalla marges (esq dalt dre baix, px)
    python W3/BlocA/experiments/01_image_patches.py --plots-only

Sortida a W3/BlocA/results/A1_imatge/: exemple_imatge.png, resultats_folds.csv, ranking.csv, analisi.md, gràfiques.
"""
import argparse
import functools
import itertools

import _common
from _common import out_dir, paired, summarize, fmt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src import visual
from src.config import SEED, IMAGES_DIR
from src.cv import fold_data, fold_histograms, fold_models, score_folds
from src.cleaning import get_valid_files
from src.data import get_folds
from src.features import audio_to_image_path, extract_tracks

RF = lambda: RandomForestClassifier(200, random_state=SEED, n_jobs=-1)


def example_figure(files, crop, step, sizes, out):
    """Per COMPROVAR visualment marges/eixos i la graella de descriptors."""
    p = audio_to_image_path(files[0], IMAGES_DIR)
    from PIL import Image
    raw = Image.open(p)
    g = visual.load_gray(p, crop)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].imshow(raw); ax[0].set_title(f"original {raw.size[0]}×{raw.size[1]}")
    ax[1].imshow(g, cmap="gray"); ax[1].set_title(f"gris, crop={crop}")
    ax[2].imshow(g, cmap="gray")
    pts = visual._grid(g.shape, sizes[0], step)
    ax[2].scatter([x for x, _ in pts], [y for _, y in pts], s=4, c="r")
    ax[2].set_title(f"graella de descriptors (step={step}, size={sizes[0]}): {len(pts)} punts")
    fig.tight_layout(); fig.savefig(out / "exemple_imatge.png", dpi=130); plt.close(fig)


def run(a, out):
    files, y, _ = get_valid_files()
    folds, _, _ = get_folds(files, y, a.folds)
    rows = []

    def add(cfg, method, desc, k, bands, rs):
        for r in rs:
            rows.append(dict(cfg=cfg, method=method, descriptor=desc, k=k, bands=bands, **r))
        pd.DataFrame(rows).to_csv(out / "resultats_folds.csv", index=False)
        s = np.mean([r["acc"] for r in rs])
        print(f"{cfg:34s} acc={s:.3f}")

    # --- baseline W2: columnes ---
    cols = extract_tracks(files, "imgcols")
    for k in sorted(set(a.ks) | {50}):
        fd = fold_histograms(cols, y, folds, k)
        add(f"columnes, k={k}", "columnes (W2)", "-", k, 1, score_folds(fd, RF))

    # --- patrons 2D ---
    for desc in a.descriptors:
        if desc == "sift" and visual.cv2 is None:
            print("[AVÍS] opencv-python no instal·lat: s'omet SIFT"); continue
        items = visual.extract_visual(files, desc, a.step, tuple(a.sizes), tuple(a.crop))
        print(f"{desc}: {np.mean([len(d) for d, _ in items]):.0f} descriptors/imatge")
        for k in a.ks:
            models = fold_models(items, folds, k, fit=lambda t, kk, s: visual.fit_vocab(t, kk, s))
            for bands in a.bands:
                fd = fold_data(items, y, folds, models, hist=functools.partial(_hist, bands=bands))
                add(f"{desc}, k={k}, bandes={bands}", f"{desc} (patrons 2D)", desc, k, bands, score_folds(fd, RF))


def _hist(items, km, bands):
    return visual.bovw_hist(items, km, bands)


def report(out):
    df = pd.read_csv(out / "resultats_folds.csv")
    g = summarize(df, ["cfg", "method", "descriptor", "k", "bands"]).sort_values("acc", ascending=False)
    g.round(4).to_csv(out / "ranking.csv", index=False)

    # gràfica: top configuracions amb barres d'error (std entre folds)
    t = g.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = {"columnes (W2)": "tab:gray", "sift (patrons 2D)": "tab:blue", "patch (patrons 2D)": "tab:green"}
    ax.barh(t.cfg, t.acc, xerr=t.acc_std, capsize=3, color=[colors.get(m, "tab:purple") for m in t.method])
    ax.set(xlabel="Accuracy (K-fold, mitjana ± std entre folds)", title="A1 · Imatge: columnes vs patrons 2D")
    ax.set_xlim(max(0, t.acc.min() - 0.1), None); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "01_top_configuracions.png", dpi=150); plt.close(fig)

    # gràfica: k × bandes per descriptor
    pat = g[g.descriptor != "-"]
    if len(pat):
        fig, axes = plt.subplots(1, pat.descriptor.nunique(), figsize=(5.5 * pat.descriptor.nunique(), 4), squeeze=False)
        base = g[g.method == "columnes (W2)"]
        for ax, (d, sub) in zip(axes[0], pat.groupby("descriptor")):
            for b, s in sub.groupby("bands"):
                s = s.sort_values("k"); ax.errorbar(s.k, s.acc, yerr=s.acc_std, marker="o", capsize=3, label=f"{b} banda(es)")
            if len(base):
                ax.axhline(base.acc.max(), color="gray", ls="--", label="millor columnes (W2)")
            ax.set_xscale("log"); ax.set(title=f"{d}", xlabel="k (vocabulari visual)", ylabel="Accuracy"); ax.grid(alpha=.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "02_k_i_bandes.png", dpi=150); plt.close(fig)

    # anàlisi automàtica
    best = g.iloc[0]
    bcol = g[g.method == "columnes (W2)"].iloc[0]
    L = ["# Anàlisi automàtica A1 · imatge", "",
         "_Xifres calculades automàticament; la interpretació va al README del Bloc A (D7)._", "",
         f"- Folds: {int(best.n_folds)} · validació = 1/{int(best.n_folds)} de train+validation (≈85% de les pistes)",
         f"- **Millor configuració:** `{best.cfg}` → {fmt(best.acc, best.acc_std)} (macro F1 {best.f1:.3f})",
         f"- **Millor baseline de columnes (W2):** `{bcol.cfg}` → {fmt(bcol.acc, bcol.acc_std)}"]
    p = paired(df, "cfg", best.cfg, bcol.cfg)
    L.append(f"- Diferència aparellada millor − columnes: {p['mean']*100:+.1f} punts (EE {p['se']*100:.1f}); "
             f"millor en {p['wins']}/{p['n']} folds → **{p['verdict']}**")
    L += ["", "## Millor configuració de cada mètode", "", "| Mètode | Configuració | Accuracy (± std folds) | Macro F1 |", "|---|---|---|---|"]
    for m, s in g.groupby("method"):
        r = s.iloc[0]
        L.append(f"| {m} | `{r.cfg}` | {fmt(r.acc, r.acc_std)} | {r.f1:.3f} |")
    if len(pat):
        L += ["", "## Efecte de les bandes de freqüència (mateix descriptor i k)", "", "| Descriptor | k | bandes=1 | bandes>1 | diferència |", "|---|---|---|---|---|"]
        for (d, k), s in pat.groupby(["descriptor", "k"]):
            b1 = s[s.bands == 1]; bm = s[s.bands > 1]
            if len(b1) and len(bm):
                bb = bm.sort_values("acc", ascending=False).iloc[0]
                L.append(f"| {d} | {k} | {b1.acc.iloc[0]:.3f} | {bb.acc:.3f} (bandes={bb.bands}) | {(bb.acc - b1.acc.iloc[0])*100:+.1f} pts |")
    L += ["", "## Precaucions", "",
          "- La millor de moltes configuracions s'ha triat sobre els mateixos folds: lleuger optimisme (winner's curse).",
          "- Si el millor `k` és el màxim provat, l'òptim pot ser més gran.",
          "- Mireu `exemple_imatge.png`: si hi ha marges/eixos, reexecuteu amb `--crop` i compareu."]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:8]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--descriptors", nargs="+", default=["sift", "patch"], choices=["sift", "patch"])
    p.add_argument("--ks", type=int, nargs="+", default=[100, 300, 1000])
    p.add_argument("--bands", type=int, nargs="+", default=[1, 3])
    p.add_argument("--step", type=int, default=16)
    p.add_argument("--sizes", type=int, nargs="+", default=[16])
    p.add_argument("--crop", type=int, nargs=4, default=[0, 0, 0, 0], metavar=("ESQ", "DALT", "DRE", "BAIX"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--plots-only", action="store_true")
    a = p.parse_args()
    out = out_dir("A1_imatge")
    if not a.plots_only:
        files, _, _ = get_valid_files()
        example_figure(files, tuple(a.crop), a.step, a.sizes, out)
        run(a, out)
    report(out)
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()
