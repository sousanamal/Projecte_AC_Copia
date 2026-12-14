"""Gràfiques i anàlisi automàtica de l'escombrat en dues etapes del Bloc C (les fa servir src/sweep.py).
Mateix codi que W3/BlocA/experiments/sweep_plots.py; aquí les sortides van a results/sweep/<estratègia>/<feature>/
(estratègia = artist o random) i l'atzar és 1/3.

SENSE K-FOLD: cada punt és l'accuracy a VALIDATION d'una sola partició train -> validation. Les barres d'error són
l'error estàndard binomial EE = sqrt(p(1-p)/n_val). Una configuració és «indistingible» de la millor si
|Δ| < 2·EE(Δ), amb EE(Δ) = sqrt(EE_a² + EE_b²) (orientatiu i conservador: les dues es mesuren amb les mateixes pistes).

Etapa 1 (k fixa)   -> e1_01_heatmap.png, e1_02_linies.png, e1_03_frames_temps.png, e1_04_ranking.png,
                      etapa1_ranking.csv, etapa1_analisi.md
Etapa 2 (k)        -> e2_01_k_per_config.png, e2_02_heatmap_config_k.png, e2_03_temps_k.png,
                      etapa2_ranking.csv, etapa2_analisi.md
Conjunta          -> results/sweep/<estratègia>/k_caracteristiques.png i .md
"""
import math

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import FEATURE_LABEL, FEATURES, RESULTS_DIR, GENRES

CFG_COLS = ["n_fft", "overlap", "sift_step", "sift_size"]   # sift_* sempre 0 a FMA (mateix format que el Bloc A)
STRATEGY = "artist"                                         # el fixa src/sweep.py abans de cridar les funcions


def set_strategy(strategy):
    global STRATEGY
    STRATEGY = strategy


def chance():
    return 1.0 / len(GENRES)


def out_dir(section, feature=None):
    d = RESULTS_DIR / section / STRATEGY / (feature or "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def sweep_stage_csv(feature, stage):
    return RESULTS_DIR / "sweep" / STRATEGY / feature / f"etapa{stage}_{feature}.csv"

COL = {"mfcc": "tab:blue", "mel": "tab:orange", "img": "tab:green"}


# ------------------------------------------------------------------ utilitats
def _fill(df):
    df = df.copy()
    for c in CFG_COLS:
        if c not in df:
            df[c] = 0
    if "temps_s" not in df and "temps_fold_s" in df:
        df["temps_s"] = df["temps_fold_s"]
    for c in ["train_acc", "frames_per_pista", "temps_s", "n_val"]:
        if c not in df:
            df[c] = np.nan
    return df


def aggregate(df):
    """Una fila per configuració + k: accuracy de validation i el seu error estàndard binomial (columna acc_se;
    acc_std és un àlies d'acc_se perquè la resta del codi dibuixi les barres d'error)."""
    df = _fill(df)
    g = (df.groupby(CFG_COLS + ["k"])
           .agg(acc=("val_acc", "mean"), f1=("val_f1", "mean"), train=("train_acc", "mean"),
                n_val=("n_val", "max"), frames=("frames_per_pista", "mean"), temps=("temps_s", "mean"),
                n=("val_acc", "size"))
           .reset_index())
    nv = g.n_val.fillna(150)
    g["acc_se"] = np.sqrt(g.acc * (1 - g.acc) / nv)
    g["acc_std"] = g["acc_se"]
    g["hop"] = [max(1, int(round(n * (1 - o)))) if n else 0 for n, o in zip(g.n_fft, g.overlap)]
    return g


def label(feature, r, with_k=False):
    """Nom curt d'una configuració (fila amb n_fft/overlap o sift_step/sift_size)."""
    s = (f"step={int(r.sift_step)}, size={int(r.sift_size)}" if feature == "img"
         else f"fft={int(r.n_fft)}, ov={float(r.overlap):.0%}")
    return s + (f", k={int(r.k)}" if with_k else "")


def with_paired(df, g):
    """Afegeix a g la diferència respecte a la millor fila, el seu error estàndard binomial i el veredicte."""
    g = g.sort_values("acc", ascending=False).reset_index(drop=True)
    b = g.iloc[0]
    g["delta_vs_millor"] = g.acc - b.acc
    g["se_delta"] = np.sqrt(g.acc_se ** 2 + b.acc_se ** 2)
    g["veredicte"] = ["millor" if i == 0 else ("indistingible del millor" if abs(d) < 2 * se else "pitjor (supera el soroll)")
                      for i, (d, se) in enumerate(zip(g.delta_vs_millor, g.se_delta))]
    return g


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def _logk(ax, ks):
    ax.set_xscale("log")
    ax.set_xticks(sorted(ks))
    ax.set_xticklabels([str(int(k)) for k in sorted(ks)])
    ax.minorticks_off()


def _params(feature):
    """(paràmetre de les files, paràmetre de les columnes, etiquetes) segons la característica."""
    if feature == "img":
        return "sift_step", "sift_size", "step (px entre punts)", "size (px del tros)"
    return "n_fft", "overlap", "n_fft (mida de finestra)", "solapament"


def _fmt(p, v):
    if isinstance(v, str):
        return v
    return f"{v:.0%}" if p == "overlap" else str(int(v))


def _heat(ax, piv, rowp, colp, std=None, cmap="viridis"):
    im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([_fmt(colp, c) for c in piv.columns])
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([_fmt(rowp, r) for r in piv.index])
    vmax, vmin = np.nanmax(piv.values), np.nanmin(piv.values)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isnan(v):
                continue
            t = f"{v:.3f}" + (f"\n±{std.values[i, j]:.3f}" if std is not None else "")
            ax.text(j, i, t, ha="center", va="center", fontsize=8,
                    color="w" if v < vmin + .6 * (vmax - vmin + 1e-12) else "k",
                    fontweight="bold" if v == vmax else "normal")
    return im


# ======================================================================= ETAPA 1
def make_stage1(df, feature, k_fix, top_n):
    out = out_dir("sweep", feature)
    if not (df.k == k_fix).any():                      # p. ex. --plots-only d'un escombrat fet amb una altra k fixa
        k_fix = int(df.k.mode().iloc[0])
    df = _fill(df[df.k == k_fix])
    g = with_paired(df, aggregate(df))
    g["passa_a_etapa2"] = g.index < top_n
    g.round(4).to_csv(out / "etapa1_ranking.csv", index=False)
    rowp, colp, rowl, coll = _params(feature)
    ch = chance()
    ttl = f"{FEATURE_LABEL[feature]} · split {STRATEGY} · etapa 1 (k = {k_fix} fixa)"

    # 01 heatmap (mitjana ± std)
    piv = g.pivot_table(index=rowp, columns=colp, values="acc")
    pstd = g.pivot_table(index=rowp, columns=colp, values="acc_std")
    fig, ax = plt.subplots(figsize=(1.6 * piv.shape[1] + 3, 0.8 * piv.shape[0] + 2.5))
    im = _heat(ax, piv, rowp, colp, pstd)
    ax.set(xlabel=coll, ylabel=rowl, title=f"{ttl}\naccuracy a validation (± EE binomial)")
    fig.colorbar(im, ax=ax)
    _save(fig, out, "e1_01_heatmap.png")

    # 02 línies: efecte de cada paràmetre amb l'altre fix
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for v in sorted(g[colp].unique()):
        d = g[np.isclose(g[colp], v)].sort_values(rowp)
        axes[0].errorbar(d[rowp].astype(str) if feature == "img" else np.log2(d[rowp]), d.acc, yerr=d.acc_std,
                         marker="o", capsize=3, label=f"{coll.split(' ')[0]}={_fmt(colp, v)}")
    for v in sorted(g[rowp].unique()):
        d = g[np.isclose(g[rowp], v)].sort_values(colp)
        axes[1].errorbar(d[colp] * (100 if colp == "overlap" else 1), d.acc, yerr=d.acc_std, marker="o",
                         capsize=3, label=f"{rowl.split(' ')[0]}={_fmt(rowp, v)}")
    if feature != "img":
        ffts = sorted(g.n_fft.unique())
        axes[0].set_xticks(np.log2(ffts)); axes[0].set_xticklabels([int(f) for f in ffts])
    axes[0].set(xlabel=rowl, ylabel="Accuracy validation (± EE)", title=f"Efecte de {rowl.split(' ')[0]}")
    axes[1].set(xlabel=coll + (" (%)" if colp == "overlap" else ""), title=f"Efecte de {coll.split(' ')[0]}")
    for a_ in axes:
        a_.axhline(ch, color="gray", ls=":", lw=1)
        a_.grid(alpha=.3); a_.legend(fontsize=8)
    fig.suptitle(ttl)
    _save(fig, out, "e1_02_linies.png")

    # 03 frames per pista i cost: és l'efecte dels paràmetres només «més frames»?
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for r in g.itertuples():
        c = "tab:red" if r.passa_a_etapa2 else "tab:blue"
        axes[0].errorbar(r.frames, r.acc, yerr=r.acc_std, marker="o", color=c, capsize=3)
        axes[0].annotate(label(feature, r), (r.frames, r.acc), fontsize=7, xytext=(4, 3), textcoords="offset points")
        axes[1].scatter(r.frames, r.temps, color=c)
        axes[1].annotate(label(feature, r), (r.frames, r.temps), fontsize=7, xytext=(4, 3), textcoords="offset points")
    unit = "descriptors SIFT per imatge" if feature == "img" else "frames per pista"
    axes[0].set(xscale="log", xlabel=unit, ylabel="Accuracy validation (± EE)", title="Accuracy vs. quantitat de frames\n(vermell = passa a l'etapa 2)")
    axes[1].set(xscale="log", xlabel=unit, ylabel="segons (K-Means + histogrames + RF)", title="Cost de cada configuració")
    for a_ in axes:
        a_.grid(alpha=.3)
    _save(fig, out, "e1_03_frames_temps.png")

    # 04 rànquing amb std i veredicte aparellat
    gg = g.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.38 * len(g) + 1.8))
    cols = ["tab:red" if p else ("tab:blue" if v != "pitjor (supera el soroll)" else "lightgray")
            for p, v in zip(gg.passa_a_etapa2, gg.veredicte)]
    ax.barh(range(len(gg)), gg.acc, xerr=gg.acc_std, color=cols, capsize=3)
    for i, r in enumerate(gg.itertuples()):
        ax.text(r.acc + r.acc_std + .004, i, f"{r.acc:.3f}", va="center", fontsize=7)
    ax.set_yticks(range(len(gg))); ax.set_yticklabels([label(feature, r) for r in gg.itertuples()], fontsize=8)
    lo = max(0, g.acc.min() - g.acc_std.max() - .05)
    ax.set_xlim(lo, min(1, g.acc.max() + g.acc_std.max() + .05))
    ax.set(xlabel="Accuracy a validation (± EE binomial)",
           title=f"{ttl}: rànquing\nvermell = top {top_n} (etapa 2) · blau = indistingible del millor · gris = pitjor")
    ax.grid(axis="x", alpha=.3)
    _save(fig, out, "e1_04_ranking.png")

    write_stage1_analysis(df, g, feature, k_fix, top_n, out)


def _range_effect(g, p):
    """Rang (màx − mín) de l'accuracy mitjana segons el paràmetre p, fent la mitjana sobre l'altre paràmetre."""
    m = g.groupby(p).acc.mean()
    return m, (m.max() - m.min())


def write_stage1_analysis(df, g, feature, k_fix, top_n, out):
    b = g.iloc[0]
    nv = int(b.n_val) if not np.isnan(b.n_val) else 0
    se_bin = float(b.acc_se)
    rowp, colp, rowl, coll = _params(feature)
    what = "paràmetres del SIFT dens (step × size)" if feature == "img" else "mida de finestra × solapament"
    L = [f"# Escombrat · etapa 1 · {FEATURE_LABEL[feature]} · split {STRATEGY}", "",
         "_Xifres calculades automàticament. La interpretació va al README (D8)._", "",
         f"- Què varia: **{what}**; k fixa = **{k_fix}**; Random Forest (200 arbres).",
         f"- **Sense K-fold:** diccionari i classificador entrenats amb el train; accuracy mesurada a validation ({nv} pistes). Test no tocat.",
         f"- Configuracions provades: {len(g)}. **Millor:** {label(feature, b)} → accuracy **{b.acc:.3f}** (EE binomial ±{se_bin:.3f}), macro F1 {b.f1:.3f}.",
         f"- Soroll: amb {nv} pistes, l'error estàndard és ≈ {se_bin*100:.1f} punts. «Indistingible» vol dir |Δ| < 2·EE(Δ) "
         "(EE(Δ) = sqrt(EE_a² + EE_b²), orientatiu).",
         f"- Passen a l'etapa 2 les **{top_n}** primeres. Indistingibles del millor: "
         f"{int((g.veredicte != 'pitjor (supera el soroll)').sum())} de {len(g)}.", "",
         "| # | Configuració | Accuracy val (± EE) | Macro F1 | Train | " +
         ("Descriptors/imatge" if feature == "img" else "Frames/pista") + " | Segons | Δ vs millor (EE) | Veredicte | Etapa 2 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        L.append(f"| {r.Index+1} | {label(feature, r)} | {r.acc:.3f} ± {r.acc_se:.3f} | {r.f1:.3f} | "
                 f"{r.train:.3f} | {r.frames:.0f} | {r.temps:.1f} | {r.delta_vs_millor*100:+.1f} ({r.se_delta*100:.1f}) | {r.veredicte} | "
                 f"{'✔' if r.passa_a_etapa2 else ''} |")
    m1, r1 = _range_effect(g, rowp)
    m2, r2 = _range_effect(g, colp)
    L += ["", "## Efecte de cada paràmetre (mitjana sobre l'altre)", "",
          f"- **{rowl}**: " + ", ".join(f"{_fmt(rowp, k)} → {v:.3f}" for k, v in m1.items()) + f" · rang {r1*100:.1f} punts.",
          f"- **{coll}**: " + ", ".join(f"{_fmt(colp, k)} → {v:.3f}" for k, v in m2.items()) + f" · rang {r2*100:.1f} punts.",
          f"- Un rang per sota de ~{2*se_bin*100:.1f} punts és comparable amb el soroll: el paràmetre gairebé no importa.",
          f"- Correlació entre quantitat de frames per pista i accuracy (Spearman): {g[['frames', 'acc']].corr(method='spearman').iloc[0, 1]:+.2f}; "
          f"entre frames i temps: {g[['frames', 'temps']].corr(method='spearman').iloc[0, 1]:+.2f}."]
    if feature != "img":
        L += ["", "## Control de hop (mateix hop = mateix nombre de frames, finestra diferent)", "",
              "| hop | Configuracions (accuracy) |", "|---|---|"]
        for h, d in g.groupby("hop"):
            if len(d) > 1:
                L.append(f"| {h} | " + " · ".join(f"{label(feature, r)}: {r.acc:.3f}" for r in d.itertuples()) + " |")
        L.append("\nSi finestres diferents amb el mateix hop rendeixen igual, el que importa és el nombre de frames, no la mida de finestra.")
    else:
        L += ["", "Nota: size < step deixa forats entre els trossos descrits; size > step fa que es solapin. "
              "Un step més petit dona més descriptors per imatge (més cost de K-Means i d'histograma)."]
    L += ["", "## Gràfiques", "",
          "- `e1_01_heatmap.png`: accuracy de validation (± EE) de cada combinació.",
          "- `e1_02_linies.png`: efecte de cada paràmetre amb l'altre fix.",
          "- `e1_03_frames_temps.png`: accuracy i cost segons la quantitat de frames/descriptors.",
          "- `e1_04_ranking.png`: rànquing amb el veredicte i les que passen a l'etapa 2."]
    (out / "etapa1_analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ======================================================================= ETAPA 2
def make_stage2(df, feature, k_fix):
    out = out_dir("sweep", feature)
    df = _fill(df)
    g = with_paired(df, aggregate(df))
    g.round(4).to_csv(out / "etapa2_ranking.csv", index=False)
    cfgs = g.drop_duplicates(CFG_COLS)[CFG_COLS]             # ordenades per la millor accuracy assolida
    ks = sorted(g.k.unique())
    ch = chance()
    ttl = f"{FEATURE_LABEL[feature]} · split {STRATEGY} · etapa 2 (k sobre les {len(cfgs)} millors)"

    # 01 corbes de k per configuració
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for i, c in enumerate(cfgs.itertuples()):
        d = g[(g[CFG_COLS] == pd.Series(c._asdict())[CFG_COLS]).all(axis=1)].sort_values("k")
        ax.errorbar(d.k * (1 + 0.015 * (i - len(cfgs) / 2)), d.acc, yerr=d.acc_std, marker="o", capsize=3,
                    lw=2 if i == 0 else 1.2, label=label(feature, c))
    b = g.iloc[0]
    ax.annotate(f"millor: {label(feature, b, True)}\nacc={b.acc:.3f}", (b.k, b.acc), xytext=(10, -45),
                textcoords="offset points", arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.axvline(k_fix, color="gray", ls="--", lw=1, label=f"k de l'etapa 1 ({k_fix})")
    ax.axhline(ch, color="gray", ls=":", lw=1)
    _logk(ax, ks)
    ax.set(xlabel="k (mida del vocabulari)", ylabel="Accuracy validation (± EE binomial)", title=ttl)
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    _save(fig, out, "e2_01_k_per_config.png")

    # 02 heatmap configuració × k
    g["cfg"] = [label(feature, r) for r in g.itertuples()]
    piv = g.pivot_table(index="cfg", columns="k", values="acc").loc[[label(feature, c) for c in cfgs.itertuples()]]
    pstd = g.pivot_table(index="cfg", columns="k", values="acc_std").loc[piv.index]
    fig, ax = plt.subplots(figsize=(1.5 * len(ks) + 4, 0.7 * len(piv) + 2.2))
    im = _heat(ax, piv, "k", "k", pstd)
    ax.set_yticklabels(piv.index, fontsize=8); ax.set_xticklabels([str(int(k)) for k in piv.columns])
    ax.set(xlabel="k", ylabel="configuració", title=f"{ttl}\naccuracy validation (± EE)")
    fig.colorbar(im, ax=ax)
    _save(fig, out, "e2_02_heatmap_config_k.png")

    # 03 cost vs k (i guany)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    t = g.groupby("k").agg(temps=("temps", "mean"), acc=("acc", "max")).reset_index()
    ax.plot(t.k, t.temps, "o-", color="tab:purple", label="segons (mitjana configuracions)")
    ax2 = ax.twinx(); ax2.plot(t.k, t.acc, "s--", color="tab:blue", label="millor accuracy")
    _logk(ax, ks)
    ax.set(xlabel="k", ylabel="segons", title=f"{FEATURE_LABEL[feature]}: cost i guany de k")
    ax2.set_ylabel("millor accuracy amb aquest k")
    ax.grid(alpha=.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
    _save(fig, out, "e2_03_temps_k.png")

    write_stage2_analysis(df, g, cfgs, feature, k_fix, out)


def write_stage2_analysis(df, g, cfgs, feature, k_fix, out):
    b = g.iloc[0]
    ks = sorted(g.k.unique())
    L = [f"# Escombrat · etapa 2 (k) · {FEATURE_LABEL[feature]} · split {STRATEGY}", "",
         "_Xifres calculades automàticament. La interpretació va al README (D8)._", "",
         f"- Sense K-fold: una sola partició train -> validation ({int(b.n_val)} pistes de validation).",
         f"- Configuracions de l'etapa 1 que hi passen: {len(cfgs)}; k ∈ {[int(k) for k in ks]}; les files amb k={k_fix} són les de l'etapa 1.",
         f"- **Millor combinació: {label(feature, b, True)} → {b.acc:.3f}** (EE ±{b.acc_se:.3f}), macro F1 {b.f1:.3f}. "
         "És la que fan servir els classificadors i la comparació de splits.", "",
         "## Accuracy de validation (± EE) per configuració i k", "",
         "| Configuració | " + " | ".join(f"k={int(k)}" for k in ks) + " | millor k |", "|---" * (len(ks) + 2) + "|"]
    for c in cfgs.itertuples():
        d = g[(g[CFG_COLS] == pd.Series(c._asdict())[CFG_COLS]).all(axis=1)].set_index("k")
        cells = [f"{d.acc[k]:.3f} ± {d.acc_se[k]:.3f}" if k in d.index else "–" for k in ks]
        L.append(f"| {label(feature, c)} | " + " | ".join(cells) + f" | {int(d.acc.idxmax())} |")
    # parsimònia: el k més petit indistingible del millor, amb la mateixa configuració
    bc = g[(g[CFG_COLS] == b[CFG_COLS]).all(axis=1)].sort_values("k")
    L += ["", "## Quant aporta k", ""]
    for r in bc.itertuples():
        se = np.sqrt(r.acc_se ** 2 + b.acc_se ** 2)
        if r.k == b.k or abs(r.acc - b.acc) < 2 * se:
            L.append(f"- Amb la millor configuració, el k **més petit** indistingible del millor és **k={int(r.k)}** "
                     f"({r.acc:.3f}; Δ = {(r.acc-b.acc)*100:+.1f} ± {se*100:.1f} punts). Si es vol un model més barat, és l'alternativa defensable.")
            break
    kf = bc[bc.k == k_fix]
    if len(kf):
        r = kf.iloc[0]; se = np.sqrt(r.acc_se ** 2 + b.acc_se ** 2); d = b.acc - r.acc
        L.append(f"- Millor k vs. k={k_fix} (etapa 1), mateixa configuració: Δ = {d*100:+.1f} ± {se*100:.1f} punts → "
                 f"{'dins del soroll' if abs(d) < 2 * se else 'supera el soroll'}.")
    L.append(f"- Temps mitjà segons k: " + ", ".join(f"k={int(k)}: {t:.1f}s" for k, t in g.groupby('k').temps.mean().items()) + ".")
    L += ["", "## Gràfiques", "",
          "- `e2_01_k_per_config.png`: corba de k per a cada configuració finalista.",
          "- `e2_02_heatmap_config_k.png`: configuració × k.",
          "- `e2_03_temps_k.png`: cost i millor accuracy segons k."]
    (out / "etapa2_analisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ============================================================ CONJUNTA (k, 3 característiques)
def make_k_all():
    """Corbes de k de les característiques que ja tenen etapa 2, cadascuna amb la seva millor configuració."""
    data = {}
    for f in FEATURES:
        p = sweep_stage_csv(f, 2)
        if p.exists():
            df = _fill(pd.read_csv(p))
            data[f] = (df, with_paired(df, aggregate(df)))
    if not data:
        return
    out = out_dir("sweep")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    L = [f"# k a les característiques (split {STRATEGY}; cadascuna amb la seva millor configuració de l'etapa 1)", "",
         "| Característica | Configuració | " + " | ".join(f"k={int(k)}" for k in sorted(set().union(*[set(g.k) for _, g in data.values()]))) + " | Millor |",
         "|---" * (3 + len(set().union(*[set(g.k) for _, g in data.values()]))) + "|"]
    allk = sorted(set().union(*[set(g.k) for _, g in data.values()]))
    for f, (df, g) in data.items():
        b = g.iloc[0]
        d = g[(g[CFG_COLS] == b[CFG_COLS]).all(axis=1)].sort_values("k")
        ax.errorbar(d.k, d.acc, yerr=d.acc_std, marker="o", capsize=3, lw=2, color=COL.get(f),
                    label=f"{FEATURE_LABEL[f]} · {label(f, b)}")
        di = d.set_index("k")
        L.append(f"| {FEATURE_LABEL[f]} | {label(f, b)} | " +
                 " | ".join(f"{di.acc[k]:.3f} ± {di.acc_std[k]:.3f}" if k in di.index else "–" for k in allk) +
                 f" | k={int(b.k)} ({b.acc:.3f}) |")
    ax.axhline(chance(), color="gray", ls=":", label="atzar")
    _logk(ax, allk)
    ax.set(xlabel="k (mida del vocabulari)", ylabel="Accuracy validation (± EE binomial)",
           title=f"Efecte de k (split {STRATEGY})\n(cada característica amb la seva millor finestra)")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    _save(fig, out, "k_caracteristiques.png")
    (out / "k_caracteristiques.md").write_text("\n".join(L) + "\n", encoding="utf-8")
