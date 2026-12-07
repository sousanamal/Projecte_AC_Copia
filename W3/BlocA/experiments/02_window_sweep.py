"""A2 — Escombrat REDUÏT de k i finestra (n_fft, solapament) amb K-FOLD.

Què s'ha reduït respecte a W2 (descartat amb evidència):
  * només MFCC (log-mel empatava i és el doble de gran; la imatge es tracta a A1)
  * només Random Forest (a A4 es comparen els 3 millors classificadors)
  * solapament {0.5, 0.75}: 0 i 25% no aportaven res
I es fa la graella cap als costats on W2 tenia l'òptim a la vora: k més gran, n_fft més petit.

La graella permet un control de «hop»: 256/50% i 512/75% tenen el mateix hop (128), etc.;
així es separa «finestra curta» de «més frames per pista» (limitació de la conclusió de W2).

Ús:
    python W3/BlocA/experiments/02_window_sweep.py
    python W3/BlocA/experiments/02_window_sweep.py --ks 500 1000 2000 --n_ffts 256 512 1024 --overlaps 0.5 0.75
    python W3/BlocA/experiments/02_window_sweep.py --plots-only
(el CSV es desa progressivament i es REPRÈN: les configuracions ja fetes no es recalculen)

Sortida a W3/BlocA/results/A2_finestra/<feature>/: sweep_folds.csv, ranking.csv, top_configs.csv,
best_config.json, analisi.md i gràfiques.
"""
import argparse
import itertools
import sys

import _common
from _common import out_dir, paired, save_json, summarize, fmt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import SEED
from src.cv import fold_histograms, score_folds
from src.data import get_data
from src.features import hop_from_overlap

RF = lambda: RandomForestClassifier(200, random_state=SEED, n_jobs=-1)


def run(a, out):
    csv = out / "sweep_folds.csv"
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(int(r["n_fft"]), round(float(r["overlap"]), 2), int(r["k"])) for r in rows}
    for n_fft, ov in itertools.product(a.n_ffts, a.overlaps):
        todo = [k for k in a.ks if (n_fft, round(ov, 2), k) not in done]
        if not todo:
            continue
        D = get_data(a.feature, n_fft, ov, a.folds)
        fpt = float(np.mean([len(t) for t in D["tracks"]]))
        for k in todo:
            fd = fold_histograms(D["tracks"], D["y"], D["folds"], k)
            for r in score_folds(fd, RF):
                rows.append(dict(feature=a.feature, n_fft=n_fft, overlap=ov, hop=hop_from_overlap(n_fft, ov),
                                 k=k, frames_per_track=fpt, **r))
            pd.DataFrame(rows).to_csv(csv, index=False)
            m = np.mean([r["acc"] for r in rows[-a.folds:]])
            print(f"{a.feature} fft={n_fft:5d} ov={ov:.2f} k={k:5d} acc={m:.3f}", flush=True)


def report(out, feature):
    df = pd.read_csv(out / "sweep_folds.csv")
    df["cfg"] = [f"fft={int(r.n_fft)}, ov={r.overlap:.2f}, k={int(r.k)}" for r in df.itertuples()]
    g = summarize(df, ["cfg", "n_fft", "overlap", "hop", "k", "frames_per_track"]).sort_values("acc", ascending=False)
    g.round(4).to_csv(out / "ranking.csv", index=False)
    top = g.head(10)[["n_fft", "overlap", "k", "hop", "acc", "acc_std", "f1"]]
    top.round(4).to_csv(out / "top_configs.csv", index=False)
    b = g.iloc[0]
    save_json(out / "best_config.json", dict(feature=feature, n_fft=int(b.n_fft), overlap=float(b.overlap),
                                             k=int(b.k), acc=float(b.acc), acc_std=float(b.acc_std)))

    ovs, ffts, ks = sorted(g.overlap.unique()), sorted(g.n_fft.unique()), sorted(g.k.unique())
    # 01: corbes de k per finestra
    fig, axes = plt.subplots(1, len(ovs), figsize=(5 * len(ovs), 4.4), sharey=True, squeeze=False)
    for ax, o in zip(axes[0], ovs):
        for f in ffts:
            d = g[(g.n_fft == f) & np.isclose(g.overlap, o)].sort_values("k")
            if len(d):
                ax.errorbar(d.k, d.acc, yerr=d.acc_std, marker="o", capsize=2, label=f"n_fft={f}")
        ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.minorticks_off()
        ax.set(title=f"solapament {o:.0%}", xlabel="k"); ax.grid(alpha=.3)
    axes[0][0].set_ylabel("Accuracy (K-fold, ± std folds)"); axes[0][-1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "01_k_per_finestra.png", dpi=150); plt.close(fig)
    # 02: heatmaps n_fft × k
    fig, axes = plt.subplots(1, len(ovs), figsize=(5.2 * len(ovs), 3.8), squeeze=False)
    for ax, o in zip(axes[0], ovs):
        piv = g[np.isclose(g.overlap, o)].pivot(index="n_fft", columns="k", values="acc")
        im = ax.imshow(piv.values, cmap="viridis", aspect="auto", origin="lower")
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
        vm = np.nanmean([np.nanmax(piv.values), np.nanmin(piv.values)])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="k" if v > vm else "w")
        ax.set(title=f"solapament {o:.0%}", xlabel="k", ylabel="n_fft"); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(out / "02_heatmaps_nfft_k.png", dpi=150); plt.close(fig)
    # 03: top 10
    t = g.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(t.cfg, t.acc, xerr=t.acc_std, capsize=3, color="tab:blue")
    ax.set_xlim(max(0, t.acc.min() - 0.08), None); ax.grid(axis="x", alpha=.3)
    ax.set(xlabel="Accuracy (K-fold)", title="A2 · 10 millors configuracions"); fig.tight_layout()
    fig.savefig(out / "03_top10.png", dpi=150); plt.close(fig)

    # anàlisi
    nf = int(b.n_folds)
    L = [f"# Anàlisi automàtica A2 · finestra i k ({feature})", "",
         "_Xifres calculades automàticament; la interpretació va al README del Bloc A (D8)._", "",
         f"- Configuracions: {len(g)} · folds per configuració: {nf}",
         f"- **Millor:** k={int(b.k)}, n_fft={int(b.n_fft)}, solapament {b.overlap:.0%} (hop {int(b.hop)}) → {fmt(b.acc, b.acc_std)}, macro F1 {b.f1:.3f}"]
    edge = []
    if int(b.k) == max(ks): edge.append("k és el màxim de la graella")
    if int(b.n_fft) == min(ffts): edge.append("n_fft és el mínim de la graella")
    if int(b.n_fft) == max(ffts): edge.append("n_fft és el màxim de la graella")
    L.append("- **Vora de la graella:** " + ("; ".join(edge) + " → l'òptim pot ser fora del rang provat." if edge else "no (òptim a l'interior)."))
    L += ["", "## Top 10 (mitjana ± std entre folds) i diferència aparellada respecte la millor", "",
          "| # | n_fft | solap. | hop | k | frames/pista | Accuracy | Δ vs millor (pts, EE) | veredicte |", "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(g.head(10).itertuples(), 1):
        if i == 1:
            L.append(f"| 1 | {int(r.n_fft)} | {r.overlap:.0%} | {int(r.hop)} | {int(r.k)} | {r.frames_per_track:.0f} | {fmt(r.acc, r.acc_std)} | — | — |")
        else:
            p = paired(df, "cfg", r.cfg, b.cfg)
            L.append(f"| {i} | {int(r.n_fft)} | {r.overlap:.0%} | {int(r.hop)} | {int(r.k)} | {r.frames_per_track:.0f} | {fmt(r.acc, r.acc_std)} | {p['mean']*100:+.1f} ({p['se']*100:.1f}) | {p['verdict']} |")
    # efecte k
    L += ["", f"## Efecte de k (millor finestra: n_fft={int(b.n_fft)}, solapament {b.overlap:.0%})", "", "| k | Accuracy | Macro F1 |", "|---|---|---|"]
    for r in g[(g.n_fft == b.n_fft) & np.isclose(g.overlap, b.overlap)].sort_values("k").itertuples():
        L.append(f"| {int(r.k)} | {fmt(r.acc, r.acc_std)} | {r.f1:.3f} |")
    # efecte finestra a k fix
    L += ["", f"## Efecte de la finestra a k={int(b.k)} fix", "", "| n_fft | solapament | hop | frames/pista | Accuracy |", "|---|---|---|---|---|"]
    for r in g[g.k == b.k].sort_values(["n_fft", "overlap"]).itertuples():
        L.append(f"| {int(r.n_fft)} | {r.overlap:.0%} | {int(r.hop)} | {r.frames_per_track:.0f} | {fmt(r.acc, r.acc_std)} |")
    # control de hop
    L += ["", f"## Control de hop (k={int(b.k)}): mateix hop, finestra diferent", "",
          "Si dues finestres amb el MATEIX hop (mateix nombre de frames) rendeixen igual, l'efecte de W2 era el nombre de frames, no la mida de finestra.", "",
          "| hop | finestra (n_fft, solap.) | Accuracy |", "|---|---|---|"]
    sub = g[g.k == b.k]
    for hop, s in sub.groupby("hop"):
        if s.n_fft.nunique() > 1:
            for r in s.sort_values("n_fft").itertuples():
                L.append(f"| {int(hop)} | ({int(r.n_fft)}, {r.overlap:.0%}) | {fmt(r.acc, r.acc_std)} |")
    L += ["", "## Precaucions", "",
          "- Els folds NO són independents (comparteixen pistes d'entrenament): «supera el soroll» és orientatiu.",
          "- Triar la millor de N configuracions amb els mateixos folds infla lleugerament el resultat; les configuracions dins d'1-2 EE són indistingibles.",
          "- n_fft=256 → només 129 bins: s'usen 64 bandes mel (a 512 i 1024, 128). És un canvi de preprocessament, no només de finestra.",
          "- `top_configs.csv` (10 millors) és l'entrada del Bloc C."]
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:8]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="mfcc", choices=["mfcc", "mel"])
    p.add_argument("--ks", type=int, nargs="+", default=[200, 500, 1000, 2000])
    p.add_argument("--n_ffts", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--overlaps", type=float, nargs="+", default=[0.5, 0.75])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--plots-only", action="store_true")
    a = p.parse_args()
    out = out_dir("A2_finestra", a.feature)
    if not a.plots_only:
        run(a, out)
    elif not (out / "sweep_folds.csv").exists():
        sys.exit("No hi ha sweep_folds.csv. Executa sense --plots-only.")
    report(out, a.feature)
    print(f"Resultats a {out}")


if __name__ == "__main__":
    main()
