"""Gràfiques separades i anàlisi automàtica de l'escombrat (les usa 01_sweep.py).
Igual que a W2, però cada punt és ara la MITJANA DE K FOLDS i la barra d'error és la desviació entre folds."""
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import FEATURE_LABEL, n_val, out_dir

CHANCE = 0.10


def aggregate(df):
    """Una fila per configuració (n_fft, overlap, k): mitjana i std de l'accuracy entre folds."""
    g = (df.groupby(["n_fft", "overlap", "k"])
           .agg(acc=("val_acc", "mean"), acc_std=("val_acc", "std"),
                f1=("val_f1", "mean"), n=("val_acc", "size")).reset_index())
    g["acc_std"] = g.acc_std.fillna(0.0)
    return g


def sel(g, n_fft=None, overlap=None, k=None):
    d = g
    if n_fft is not None:
        d = d[d.n_fft == n_fft]
    if overlap is not None:
        d = d[np.isclose(d.overlap, overlap)]
    if k is not None:
        d = d[d.k == k]
    return d


def refs(g):
    """Finestra de referència per a les gràfiques «només varia k»: 512/50% (la millor de W2) o la més propera."""
    ffts, ovs = sorted(g.n_fft.unique()), sorted(g.overlap.unique())
    f0 = 512 if 512 in ffts else ffts[len(ffts) // 2]
    o0 = 0.5 if any(np.isclose(ovs, 0.5)) else ovs[len(ovs) // 2]
    return int(f0), float(o0)


def _hop(n_fft, ov):
    return max(1, int(round(n_fft * (1 - ov))))


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def _logk(ax, ks):
    ax.set_xscale("log")
    ax.set_xticks(sorted(ks))
    ax.set_xticklabels([str(int(k)) for k in sorted(ks)])
    ax.minorticks_off()


# ---------------------------------------------------------------- 1. només k
def plot_k_only(g, feature, out):
    f0, o0 = refs(g)
    d = sel(g, f0, o0).sort_values("k")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(d.k, d.acc, yerr=d.acc_std, marker="o", capsize=3, lw=2, label="Accuracy (K-fold)")
    ax.plot(d.k, d.f1, marker="s", ls="--", alpha=.7, label="Macro F1")
    ax.axhline(CHANCE, color="gray", ls=":", label="Atzar (10%)")
    b = d.loc[d.acc.idxmax()]
    ax.annotate(f"millor: k={int(b.k)}\nacc={b.acc:.3f}", (b.k, b.acc), textcoords="offset points",
                xytext=(15, -40), arrowprops=dict(arrowstyle="->"))
    _logk(ax, d.k)
    win = "sense finestra (imatge ja calculada)" if feature == "img" else f"finestra fixa: n_fft={f0}, solapament={o0:.0%}"
    ax.set(xlabel="k (mida del vocabulari)", ylabel="Accuracy (mitjana ± std entre folds)", ylim=(0, None),
           title=f"{FEATURE_LABEL[feature]} · efecte de k\n({win})")
    ax.grid(alpha=.3); ax.legend()
    _save(fig, out, "01_k.png")
    return int(b.k)


# ------------------------------------------------------- 2. només la finestra
def plot_window(g, feature, out, k_ref):
    f0, o0 = refs(g)
    d = sel(g, overlap=o0, k=k_ref).sort_values("n_fft")
    if len(d) > 1:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        x = np.arange(len(d))
        ax.errorbar(x, d.acc, yerr=d.acc_std, marker="o", capsize=3, lw=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(f)}\n(hop={_hop(f, o0)})" for f in d.n_fft])
        ax.set(xlabel="Mida de la finestra n_fft (mostres)", ylabel="Accuracy (K-fold)",
               title=f"{FEATURE_LABEL[feature]} · efecte de la mida de finestra\n(k={k_ref}, solapament={o0:.0%})")
        ax.grid(alpha=.3)
        _save(fig, out, "02a_finestra_mida.png")
    d = sel(g, n_fft=f0, k=k_ref).sort_values("overlap")
    if len(d) > 1:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        x = np.arange(len(d))
        ax.errorbar(x, d.acc, yerr=d.acc_std, marker="o", capsize=3, lw=2, color="tab:orange")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{o:.0%}\n(hop={_hop(f0, o)})" for o in d.overlap])
        ax.set(xlabel="Solapament entre finestres", ylabel="Accuracy (K-fold)",
               title=f"{FEATURE_LABEL[feature]} · efecte del solapament\n(k={k_ref}, n_fft={f0})")
        ax.grid(alpha=.3)
        _save(fig, out, "02b_finestra_solapament.png")


# ------------------------------------------------------------- 3. combinacions
def plot_combinations(g, feature, out):
    ovs, ffts = sorted(g.overlap.unique()), sorted(g.n_fft.unique())
    if len(ovs) * len(ffts) > 1:
        fig, axes = plt.subplots(1, len(ovs), figsize=(4.3 * len(ovs), 4.4), sharey=True, squeeze=False)
        for ax, o in zip(axes[0], ovs):
            for f in ffts:
                d = sel(g, f, o).sort_values("k")
                ax.errorbar(d.k, d.acc, yerr=d.acc_std, marker="o", capsize=2, label=f"n_fft={int(f)}")
            _logk(ax, g.k.unique())
            ax.set(title=f"solapament {o:.0%}", xlabel="k"); ax.grid(alpha=.3)
        axes[0][0].set_ylabel("Accuracy (K-fold)"); axes[0][-1].legend(fontsize=8)
        fig.suptitle(f"{FEATURE_LABEL[feature]} · k × finestra")
        _save(fig, out, "03a_combinacions_k_finestra.png")

    t = g.sort_values("acc", ascending=False).head(10).iloc[::-1]
    if feature == "img":
        labels = [f"k={int(r.k)}" for r in t.itertuples()]
    else:
        labels = [f"k={int(r.k)} · fft={int(r.n_fft)} · ov={r.overlap:.0%}" for r in t.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, t.acc, xerr=t.acc_std, color="tab:blue", capsize=3)
    ax.set(xlabel="Accuracy (K-fold)", title=f"{FEATURE_LABEL[feature]} · 10 millors configuracions")
    ax.set_xlim(max(0, t.acc.min() - 0.08), None); ax.grid(axis="x", alpha=.3)
    _save(fig, out, "03b_top10_configuracions.png")


# -------------------------------------------------------------- 4. matrius
def _heat(piv, xlabel, ylabel, title, path_out, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
    vmid = (np.nanmax(piv.values) + np.nanmin(piv.values)) / 2
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="k" if v > vmid else "w")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    fig.colorbar(im, label="Accuracy (K-fold)")
    _save(fig, out, path_out)


def plot_heatmaps(g, feature, out, best):
    if g.n_fft.nunique() > 1 and g.k.nunique() > 1:
        piv = sel(g, overlap=best.overlap).pivot(index="n_fft", columns="k", values="acc")
        _heat(piv, "k", "n_fft", f"{FEATURE_LABEL[feature]} · n_fft × k (solapament={best.overlap:.0%})",
              "04a_matriu_nfft_k.png", out)
    if g.n_fft.nunique() > 1 and g.overlap.nunique() > 1:
        piv = sel(g, k=int(best.k)).pivot(index="n_fft", columns="overlap", values="acc")
        piv.columns = [f"{c:.0%}" for c in piv.columns]
        _heat(piv, "Solapament", "n_fft", f"{FEATURE_LABEL[feature]} · n_fft × solapament (k={int(best.k)})",
              "04b_matriu_nfft_solapament.png", out)


# ----------------------------------------------------------------------- 5. 3D
def _surf(X, Y, Z, bx, by, bz, xlabel, ylabel, xt, xtl, yt, ytl, title, out, name):
    fig = plt.figure(figsize=(7.5, 6)); ax = fig.add_subplot(projection="3d")
    try:
        ax.plot_trisurf(X, Y, Z, cmap="viridis", alpha=.8)
    except Exception:       # amb pocs punts (graella petita) no es pot triangular: només dibuixem punts
        pass
    ax.scatter(X, Y, Z, c=Z, cmap="viridis", s=25)
    ax.scatter([bx], [by], [bz], color="red", marker="*", s=180, label=f"màxim: {bz:.3f}")
    ax.set_xticks(xt); ax.set_xticklabels(xtl); ax.set_yticks(yt); ax.set_yticklabels(ytl)
    ax.set(xlabel=xlabel, ylabel=ylabel, zlabel="Accuracy (K-fold)", title=title)
    ax.view_init(elev=25, azim=-60); ax.legend(loc="upper left")
    _save(fig, out, name)


def plot_3d(g, feature, out, best):
    if g.n_fft.nunique() > 1 and g.k.nunique() > 1:
        d = sel(g, overlap=best.overlap)
        ks, ffts = sorted(d.k.unique()), sorted(d.n_fft.unique())
        _surf(np.log2(d.k), np.log2(d.n_fft), d.acc, math.log2(best.k), math.log2(best.n_fft), best.acc,
              "k", "n_fft", np.log2(ks), ks, np.log2(ffts), [int(f) for f in ffts],
              f"{FEATURE_LABEL[feature]} · k × n_fft (solapament={best.overlap:.0%})", out, "05a_3d_k_nfft.png")
    if g.n_fft.nunique() > 1 and g.overlap.nunique() > 1:
        d = sel(g, k=int(best.k))
        ovs, ffts = sorted(d.overlap.unique()), sorted(d.n_fft.unique())
        _surf(d.overlap * 100, np.log2(d.n_fft), d.acc, best.overlap * 100, math.log2(best.n_fft), best.acc,
              "Solapament (%)", "n_fft", [o * 100 for o in ovs], [f"{o:.0%}" for o in ovs],
              np.log2(ffts), [int(f) for f in ffts],
              f"{FEATURE_LABEL[feature]} · solapament × n_fft (k={int(best.k)})", out, "05b_3d_solapament_nfft.png")


# ------------------------------------------------------------ anàlisi automàtica
def write_analysis(df, g, feature, out, k_ref):
    nv = n_val()
    best = g.loc[g.acc.idxmax()]
    f0, o0 = refs(g)
    # Error estàndard binomial amb TOTES les pistes avaluades (cada pista és validació un cop)
    se = math.sqrt(best.acc * (1 - best.acc) / nv) if nv else None
    tol = se if se else 0.01
    L = [f"# Anàlisi automàtica de l'escombrat · {FEATURE_LABEL[feature]}", "",
         "_Xifres calculades automàticament a partir del CSV. La interpretació va al README (decisions D7-D10)._", "",
         "## Dades de l'escombrat",
         f"- Configuracions: {len(g)} · folds per configuració: {df.fold.nunique()} · pistes avaluades en total: {nv}",
         f"- **Millor configuració:** k={int(best.k)}"
         + ("" if feature == "img" else f", n_fft={int(best.n_fft)}, solapament={best.overlap:.0%}")
         + f" → accuracy {best.acc:.3f} ± {best.acc_std:.3f} (std entre folds), macro F1 {best.f1:.3f}"]
    if se:
        L.append(f"- **Soroll de l'estimació:** error estàndard binomial ≈ {se:.3f} (≈{se*100:.1f} punts) amb {nv} pistes. "
                 f"Diferències menors que ~{2*se*100:.1f} punts no es poden distingir.")
    ks, ffts = sorted(g.k.unique()), sorted(g.n_fft.unique())
    edge = []
    if int(best.k) == max(ks): edge.append("k és el màxim de la graella")
    if feature != "img" and int(best.n_fft) == min(ffts): edge.append("n_fft és el mínim de la graella")
    L.append("- **Vora de la graella:** " + ("; ".join(edge) + " → l'òptim pot ser fora del rang provat." if edge else "no (òptim a l'interior)."))

    dk = sel(g, f0, o0).sort_values("k")
    L += ["", "## Efecte de k (només varia k)" + ("" if feature == "img" else f" · finestra fixa n_fft={f0}, solapament={o0:.0%}"),
          "", "| k | Accuracy | Macro F1 |", "|---|---|---|"]
    L += [f"| {int(r.k)} | {r.acc:.3f} ± {r.acc_std:.3f} | {r.f1:.3f} |" for r in dk.itertuples()]
    ok = dk[dk.acc >= dk.acc.max() - tol]
    L.append(f"\n- Millor k: **{int(dk.loc[dk.acc.idxmax()].k)}**. A partir de **k={int(ok.k.min())}** l'accuracy ja és "
             f"indistingible del màxim (marge = {tol*100:.1f} punts).")

    if feature != "img":
        dw = sel(g, overlap=o0, k=k_ref); do = sel(g, n_fft=f0, k=k_ref)
        rf, ro = dw.acc.max() - dw.acc.min(), do.acc.max() - do.acc.min()
        def verdict(r): return "" if not se else (" → dins del soroll" if r < 2 * se else " → supera el soroll")
        L += ["", f"## Efecte de la finestra (k={k_ref} fix)", "",
              f"- Mida de finestra (solapament {o0:.0%}): rang de {rf*100:.1f} punts{verdict(rf)}. Millor n_fft = {int(dw.loc[dw.acc.idxmax()].n_fft)}.",
              f"- Solapament (n_fft={f0}): rang de {ro*100:.1f} punts{verdict(ro)}. Millor solapament = {do.loc[do.acc.idxmax()].overlap:.0%}."]
        bk = g.loc[g.groupby(["n_fft", "overlap"]).acc.idxmax()]
        L += ["", "## Interacció k × finestra: millor k per finestra", "", "| n_fft | Solapament | hop | Millor k | Accuracy |", "|---|---|---|---|---|"]
        L += [f"| {int(r.n_fft)} | {r.overlap:.0%} | {_hop(int(r.n_fft), r.overlap)} | {int(r.k)} | {r.acc:.3f} |" for r in bk.itertuples()]
        # Control de hop: dues finestres amb el mateix hop tenen el mateix nombre de frames per pista
        L += ["", f"## Control de hop (k={int(best.k)}): mateix hop = mateix nombre de frames", "",
              "| hop | n_fft | Solapament | Accuracy |", "|---|---|---|---|"]
        s = g[g.k == best.k].copy(); s["hop"] = [_hop(int(a), b) for a, b in zip(s.n_fft, s.overlap)]
        for hop, grp in s.groupby("hop"):
            if len(grp) > 1:
                L += [f"| {hop} | {int(r.n_fft)} | {r.overlap:.0%} | {r.acc:.3f} |" for r in grp.itertuples()]
        L.append("\n- Si finestres diferents amb el MATEIX hop rendeixen igual, l'efecte de W2 era el nombre de frames, no la mida de finestra.")
    (out / "analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def make_all(df, feature):
    out = out_dir("sweep", feature)
    g = aggregate(df)
    g.sort_values("acc", ascending=False).round(4).to_csv(out / "ranking.csv", index=False)
    best = g.loc[g.acc.idxmax()]
    k_ref = plot_k_only(g, feature, out)
    if feature != "img":
        plot_window(g, feature, out, k_ref)
    plot_combinations(g, feature, out)
    plot_heatmaps(g, feature, out, best)
    plot_3d(g, feature, out, best)
    write_analysis(df, g, feature, out, k_ref)
    print(f"\nTop 5 ({feature}):")
    print(g.sort_values("acc", ascending=False).head(5).round(3).to_string(index=False))
    print(f"Resultats a {out}")
