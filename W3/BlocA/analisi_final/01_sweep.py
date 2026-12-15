"""SWEEP · anàlisi final W2 + W3.  Ús (des de l'arrel del repo):  python W3/BlocA/analisi_final/01_sweep.py [--feature mfcc mel img]
Idea: W2 va mirar k∈[10,500] i n_fft∈[512,4096]; W3 va mirar k∈[200,3000] i n_fft∈[128,1024]. Cada setmana, per separat, només veu un
tros de la corba i sembla plana. Aquí s'ENCADENEN els dos intervals perquè es vegi tota l'evolució (k: 10→3000; n_fft: 128→4096)."""
import argparse
from scipy.stats import spearmanr
from _common import *

SEC = "sweep"


def shade_regions(ax, a2, b2, a3, b3):
    ax.axvspan(a2, b2, color="tab:gray", alpha=.10, label="rang provat a W2")
    ax.axvspan(a3, b3, color="tab:red", alpha=.07, label="rang provat a W3")


# ---------------------------------------------------------------- k
def k_figure(f):
    g = agg_cfg(w3_stage(f, 2))
    m3 = g.groupby("k").agg(acc=("acc", "mean"), lo=("acc", "min"), hi=("acc", "max"), se=("se", "mean"), t=("temps", "mean"))
    w2 = w2_sweep(f)
    w2a = None
    if w2 is not None:
        w2a = w2[w2.n_fft > 0] if f != "img" else w2
        m2 = w2a.groupby("k").agg(acc=("acc", "mean"), lo=("acc", "min"), hi=("acc", "max"), se=("se", "mean"))
        src2 = f"W2: mitjana de {w2a.groupby(['n_fft', 'overlap']).ngroups} configuracions (banda = mín–màx)"
    else:
        ks = sorted(W2_K[f]); a = np.array([W2_K[f][k] for k in ks])
        m2 = pd.DataFrame({"acc": a, "lo": a, "hi": a, "se": binom_se(a, 150)}, index=ks)
        src2 = "W2: configuració de referència (valors del README; no hi ha sweep CSV)"
    ncfg = g.drop_duplicates(CFG).shape[0]
    shared = m2.index.intersection(m3.index)
    off = float((m3.acc[shared] - m2.acc[shared]).mean()) if len(shared) else 0.0
    chain = pd.concat([m2.acc[m2.index < m3.index.min()] + off, m3.acc])
    chain_se = pd.concat([m2.se[m2.index < m3.index.min()], m3.se])
    plateau = int(chain.index[np.argmax(chain.values >= chain.max() - 0.01)])
    allk = sorted(set(m2.index) | set(m3.index))

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))
    ax = axes[0]                                                                      # 1) crues
    shade_regions(ax, m2.index.min(), m2.index.max(), m3.index.min(), m3.index.max())
    ax.fill_between(m2.index, m2.lo, m2.hi, color=W2C, alpha=.15)
    ax.errorbar(m2.index, m2.acc, yerr=m2.se, marker="s", color=W2C, capsize=3, label=src2.split(":")[0] + " (k=10–500)")
    ax.fill_between(m3.index, m3.lo, m3.hi, color=COL[f], alpha=.15)
    ax.errorbar(m3.index, m3.acc, yerr=m3.se, marker="o", color=COL[f], capsize=3, lw=2, label=f"W3: mitjana de les {ncfg} millors configuracions (k=200–3000)")
    ax.set(xlabel="k (mida del vocabulari, escala log)", ylabel="Accuracy a validation (± EE binomial)", title="① Les dues setmanes tal com es van mesurar")
    log_ticks(ax, allk); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]                                                                      # 2) mateixes configuracions
    drawn = 0
    if w2a is not None and f != "img":
        for i, c in enumerate(g.drop_duplicates(CFG).itertuples()):
            a = w2a[(w2a.n_fft == c.n_fft) & np.isclose(w2a.overlap, c.overlap)].sort_values("k")
            if a.empty: continue
            b = g[(g.n_fft == c.n_fft) & np.isclose(g.overlap, c.overlap)].sort_values("k")
            col = f"C{i}"
            ax.plot(a.k, a.acc, ls="--", marker="s", color=col, alpha=.8); ax.plot(b.k, b.acc, marker="o", color=col, label=lab(f, c))
            drawn += 1
    if not drawn:
        for i, c in enumerate(g.drop_duplicates(CFG).itertuples()):
            b = g[(g.n_fft == c.n_fft) & np.isclose(g.overlap, c.overlap) & (g.sift_step == c.sift_step) & (g.sift_size == c.sift_size)].sort_values("k")
            ax.plot(b.k, b.acc, marker="o", color=f"C{i}", label=lab(f, c))
        ax.set_title("② Configuracions finalistes de W3 (cap de comuna amb W2)")
    else:
        ax.set_title("② Mateixa configuració: W2 (discontínua, quadrats) → W3 (contínua, cercles)")
    log_ticks(ax, allk); ax.set(xlabel="k (escala log)", ylabel="Accuracy a validation"); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower right")

    ax = axes[2]                                                                      # 3) encadenada + plateau
    ax.errorbar(chain.index, chain.values, yerr=chain_se.values, marker="o", color=COL[f], capsize=3, lw=2)
    ax.axvline(plateau, color="red", ls="--"); ax.axhline(chain.max() - 0.01, color="red", ls=":", lw=1)
    ax.annotate(f"plateau a k ≈ {plateau}\n(≤ 1 punt del màxim)", (plateau, chain[plateau]), xytext=(15, -55), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color="red"), color="red", fontsize=9)
    ax.axhline(CHANCE, color="gray", ls=":", lw=1)
    log_ticks(ax, allk); ax.set(xlabel="k (escala log)", ylabel="Accuracy (W2 desplaçada %+.3f)" % off,
                                title="③ Corba encadenada k = 10 → 3000"); ax.grid(alpha=.3)
    fig.suptitle(f"{NAME[f]} · efecte de k (RF; finestra pròpia de cada setmana)", fontsize=12)
    save(fig, SEC, f"k_encadenat_{f}.png",
         "Validation de 150 pistes; barres = error estàndard binomial. W2 i W3 usen finestres/solapaments i llavors diferents: el panell ③ només nivella les dues corbes on se solapen (k=200 i 500). "
         + ("W2 img: imatge per columnes (no SIFT), valors del README." if f == "img" else ""))


# ---------------------------------------------------------------- finestra (només àudio)
def window_figure(f):
    g1 = agg_cfg(w3_stage(f, 1))
    m3 = g1.groupby("n_fft").acc.agg(["mean", "min", "max"]); se3 = g1.groupby("n_fft").se.mean()
    kfix = int(g1.k.iloc[0])
    w2 = w2_sweep(f)
    if w2 is not None and (w2.n_fft > 0).any():
        w2a = w2[w2.n_fft > 0]; kref = 500 if (w2a.k == 500).any() else int(w2a.k.max()); sub = w2a[w2a.k == kref]
        m2 = sub.groupby("n_fft").acc.agg(["mean", "min", "max"]); se2 = sub.groupby("n_fft").se.mean(); l2 = f"W2 (k={kref}, mitjana dels solapaments)"
    else:
        a = pd.Series(W2_WIN[f]); m2 = pd.DataFrame({"mean": a, "min": a, "max": a}); se2 = pd.Series(binom_se(a.values, 150), index=a.index); kref = 500
        l2 = "W2 (k=500, ov=50%; valors README)"
    shared = m2.index.intersection(m3.index)
    off = float((m3["mean"][shared] - m2["mean"][shared]).mean()) if len(shared) else 0.0
    xs = lambda i: np.log2(np.asarray(i, dtype=float))
    allf = sorted(set(m2.index) | set(m3.index))
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))
    ax = axes[0]
    ax.axvspan(xs(512) - .3, xs(1024) + .3, color="gold", alpha=.15, label="n_fft comuns (512–1024)")
    ax.fill_between(xs(m3.index), m3["min"], m3["max"], color=COL[f], alpha=.15)
    ax.errorbar(xs(m3.index), m3["mean"], yerr=se3, marker="o", color=COL[f], lw=2, capsize=3, label=f"W3 (k={kfix}, mitjana dels 3 solapaments; banda mín–màx)")
    ax.fill_between(xs(m2.index), m2["min"], m2["max"], color=W2C, alpha=.12)
    ax.errorbar(xs(m2.index), m2["mean"], yerr=se2, marker="s", color=W2C, capsize=3, label=l2)
    ax.set_xticks(xs(allf)); ax.set_xticklabels(allf)
    ax.set(xlabel="n_fft (mostres; 22 050 Hz → 128 = 5.8 ms, 4096 = 186 ms)", ylabel="Accuracy a validation (± EE)", title="① Les dues setmanes tal com es van mesurar"); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    c3 = m3["mean"]; c2 = (m2["mean"] + off)[m2.index > m3.index.max()]
    ax.errorbar(xs(c3.index), c3, yerr=se3, marker="o", color=COL[f], lw=2, capsize=3, label="W3 (128–1024)")
    ax.errorbar(xs(c2.index), c2, yerr=se2[c2.index], marker="s", color=W2C, ls="--", capsize=3, label=f"W2 (2048–4096) desplaçada {off:+.3f}")
    ax.plot([xs(c3.index[-1]), xs(c2.index[0])], [c3.iloc[-1], c2.iloc[0]], color="gray", ls=":") if len(c2) else None
    ax.set_xticks(xs(allf)); ax.set_xticklabels(allf); ax.set(xlabel="n_fft", ylabel="Accuracy (encadenada)", title="② Corba encadenada n_fft = 128 → 4096"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax = axes[2]
    d = g1.dropna(subset=["frames"])
    for n, dd in d.groupby("n_fft"):
        ax.errorbar(dd.frames, dd.acc, yerr=dd.se, fmt="o", capsize=2, label=f"n_fft={int(n)}")
        for r in dd.itertuples(): ax.annotate(f"{r.overlap:.0%}", (r.frames, r.acc), fontsize=6, xytext=(3, 3), textcoords="offset points")
    if len(d) > 3:
        rho = spearmanr(d.frames, d.acc)[0]; ax.text(.03, .05, f"Spearman frames–accuracy = {rho:+.2f}", transform=ax.transAxes, fontsize=9, bbox=dict(fc="w", alpha=.8))
    ax.set_xscale("log"); ax.set(xlabel="frames per pista (escala log)", ylabel="Accuracy", title="③ És la finestra o simplement el nombre de frames?\n(etiqueta = solapament)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.suptitle(f"{NAME[f]} · efecte de la mida de finestra", fontsize=12)
    save(fig, SEC, f"finestra_encadenada_{f}.png",
         f"W2 va provar 512–4096 i W3 128–1024 (k diferent: {kref} vs {kfix}). El desplaçament del panell ② només iguala nivells a n_fft={','.join(map(str, shared)) or '-'}. Barres = EE binomial (150 pistes).")


# ---------------------------------------------------------------- solapament
def overlap_figure(f):
    g1 = agg_cfg(w3_stage(f, 1))
    kfix = int(g1.k.iloc[0])
    w2 = w2_sweep(f)
    if w2 is not None and (w2.n_fft > 0).any():
        w2a = w2[w2.n_fft > 0]; kref = 500 if (w2a.k == 500).any() else int(w2a.k.max()); s = w2a[w2a.k == kref].groupby("overlap").acc.mean(); l2 = f"W2 (k={kref}, mitjana de n_fft)"
    else:
        s = pd.Series(W2_OV[f]); l2 = "W2 (k=500, n_fft=2048; README)"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    ax = axes[0]
    for n, dd in g1.groupby("n_fft"):
        dd = dd.sort_values("overlap"); ax.plot(dd.overlap * 100, dd.acc, marker=".", alpha=.5, label=f"W3 n_fft={int(n)}")
    m = g1.groupby("overlap").acc.mean(); se = g1.se.mean()
    ax.errorbar(m.index * 100, m.values, yerr=se, color="k", lw=3, marker="o", capsize=4, label=f"W3 mitjana (k={kfix}) ± EE")
    ax.plot(s.index * 100, s.values, color=W2C, ls="--", marker="s", lw=2, label=l2)
    d75 = m.get(0.75, np.nan) - m.get(0.25, np.nan); ee = np.sqrt(2) * se
    ax.text(.03, .04, f"W3: Δ(75% − 25%) = {d75 * 100:+.1f} punts; ±2·EE = ±{2 * ee * 100:.1f}\n→ {'dins del soroll' if abs(d75) < 2 * ee else 'SUPERA el soroll'}", transform=ax.transAxes, fontsize=9, bbox=dict(fc="w", alpha=.85))
    ax.set(xlabel="solapament (%)", ylabel="Accuracy a validation", title="① Efecte del solapament sobre l'accuracy"); ax.set_xticks([0, 25, 50, 75]); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax = axes[1]
    cost = g1.groupby("overlap").agg(frames=("frames", "mean"), t=("temps", "mean"))
    rel = cost / cost.loc[0.25] if 0.25 in cost.index else cost / cost.iloc[0]
    w = 8
    ax.bar(rel.index * 100 - w / 2, rel.frames, w, label="frames per pista", color="tab:purple", alpha=.8)
    ax.bar(rel.index * 100 + w / 2, rel.t, w, label="temps d'execució", color="tab:red", alpha=.8)
    for x, a, b in zip(rel.index * 100, rel.frames, rel.t):
        ax.text(x - w / 2, a + .02, f"×{a:.1f}", ha="center", fontsize=8); ax.text(x + w / 2, b + .02, f"×{b:.1f}", ha="center", fontsize=8)
    ax.axhline(1, color="gray", lw=1); ax.set_xticks([25, 50, 75])
    ax.set(xlabel="solapament (%)", ylabel="cost relatiu al solapament 25%", title="② Cost: l'accuracy no puja, però frames i temps sí"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8)
    fig.suptitle(f"{NAME[f]} · efecte del solapament", fontsize=12)
    save(fig, SEC, f"solapament_{f}.png", "Sense efecte detectable a l'accuracy, el solapament només encareix el càlcul: criteri de parsimònia → el més baix (25%). Temps = K-Means + histogrames + RF d'una configuració (indicatiu, depèn de la màquina).")


# ---------------------------------------------------------------- rànquing, pareto, cost
def ranking_figure(f):
    g = agg_cfg(w3_stage(f, 1)).sort_values("acc", ascending=False).reset_index(drop=True)
    b = g.iloc[0]; thr = b.acc - 2 * np.sqrt(2) * b.se
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(g) + 2.2))
    for i, r in g.iterrows():
        ins = r.acc >= thr; col = "tab:red" if i < 5 else ("tab:blue" if ins else "lightgray")
        ax.barh(len(g) - 1 - i, r.acc, xerr=r.se, color=col, capsize=3)
        isch = f != "img" and r.n_fft == CHOSEN["n_fft"] and abs(r.overlap - CHOSEN["overlap"]) < 1e-9
        ax.text(r.acc + r.se + .004, len(g) - 1 - i, f"{r.acc:.3f} · {r.temps:.0f}s" + ("  ★ escollida" if isch else ""), va="center", fontsize=8, fontweight="bold" if isch else None)
    ax.axvspan(thr, b.acc + 2 * np.sqrt(2) * b.se, color="green", alpha=.08, label="indistingible del millor (±2·EE(Δ))")
    ax.set_yticks(range(len(g))); ax.set_yticklabels([lab(f, r) for r in g.iloc[::-1].itertuples()], fontsize=8)
    ax.set_xlim(max(0, g.acc.min() - .08), min(1, g.acc.max() + .12))
    ax.set(xlabel="Accuracy a validation (± EE)", title=f"{NAME[f]} · etapa 1 (k={int(b.k)} fixa): rànquing de configuracions\nvermell = top 5 (passen a l'etapa 2) · blau = indistingible del millor · gris = pitjor · etiqueta = accuracy · segons")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="x", alpha=.3)
    save(fig, SEC, f"rànquing_{f}.png".replace("à", "a"), "Totes les configuracions a validation de 150 pistes; la banda verda mostra quines no es poden distingir de la millor.")


def pareto_figure(f):
    d = pd.concat([agg_cfg(w3_stage(f, 1)), agg_cfg(w3_stage(f, 2))]).drop_duplicates(CFG + ["k"]).dropna(subset=["temps"]).reset_index(drop=True)
    b = d.loc[d.acc.idxmax()]; thr = b.acc - 2 * np.sqrt(2) * b.se
    ins = d[d.acc >= thr]; cheap = ins.loc[ins.temps.idxmin()]
    p = d.sort_values("temps"); front = p[p.acc > p.acc.cummax().shift(fill_value=-1)]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhspan(thr, 1, color="green", alpha=.08, label="indistingible del millor")
    ax.scatter(d.temps, d.acc, c=np.log10(d.k), cmap="viridis", s=45, zorder=3)
    sc = ax.scatter([], [], c=[], cmap="viridis")
    ax.step(front.temps, front.acc, where="post", color="k", lw=1, label="frontera de Pareto (cost–accuracy)")
    for r, txt, c in [(b, "millor", "red"), (cheap, "més barata indistingible", "green")]:
        ax.annotate(f"{txt}\n{lab(f, r, True)}\n{r.acc:.3f} · {r.temps:.0f}s", (r.temps, r.acc), xytext=(20, 25 if c == "red" else -55), textcoords="offset points", arrowprops=dict(arrowstyle="->", color=c), color=c, fontsize=8)
    if f != "img":
        ch = d[(d.n_fft == CHOSEN["n_fft"]) & np.isclose(d.overlap, CHOSEN["overlap"])]
        if len(ch):
            r = ch.loc[ch.acc.idxmax()]
            ax.scatter([r.temps], [r.acc], marker="*", s=350, c="gold", edgecolors="k", zorder=5, label=f"escollida: {lab(f, r, True)}")
    ax.set_xscale("log"); ax.set(xlabel="temps d'execució d'una configuració (s, escala log)", ylabel="Accuracy a validation", title=f"{NAME[f]} · cost vs accuracy (totes les configuracions i k provades a W3)")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(np.log10(d.k.min()), np.log10(d.k.max())), cmap="viridis"), ax=ax); cb.set_label("log10(k)")
    ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right")
    save(fig, SEC, f"pareto_cost_{f}.png", "Criteri de decisió: si diverses configuracions són indistingibles pel soroll, es tria la més barata. Temps indicatius (mateix ordinador).")


def cost_figures(f):
    g = agg_cfg(w3_stage(f, 1)).dropna(subset=["frames", "temps"]).sort_values("acc", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    for i, r in g.iterrows():
        ax.scatter(r.frames, r.temps, color="tab:red" if i < 5 else "tab:blue", s=50)
        ax.annotate(lab(f, r), (r.frames, r.temps), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set(xlabel="descriptors SIFT per imatge" if f == "img" else "frames per pista", ylabel="segons (K-Means + histogrames + RF)", title=f"{NAME[f]} · cost de cada configuració (etapa 1, k={int(g.k.iloc[0])})\nvermell = top 5 per accuracy"); ax.grid(alpha=.3)
    save(fig, SEC, f"cost_frames_temps_{f}.png", "El temps creix amb el nombre de frames (veure Spearman a l'anàlisi automàtica de W3).")
    g2 = agg_cfg(w3_stage(f, 2)); t = g2.groupby("k").agg(t=("temps", "mean"), tmin=("temps", "min"), tmax=("temps", "max"), best=("acc", "max"), mean=("acc", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 5.6)); ax.fill_between(t.k, t.tmin, t.tmax, color="tab:purple", alpha=.15)
    ax.plot(t.k, t.t, "o-", color="tab:purple", label="segons (mitjana; banda mín–màx)"); ax2 = ax.twinx()
    ax2.plot(t.k, t["mean"], "s--", color=COL[f], label="accuracy mitjana"); ax2.plot(t.k, t.best, "^:", color="k", label="millor accuracy")
    log_ticks(ax, t.k); ax.set(xlabel="k", ylabel="segons", title=f"{NAME[f]} · cost i guany de k (etapa 2)"); ax2.set_ylabel("accuracy a validation"); ax.grid(alpha=.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    save(fig, SEC, f"cost_k_{f}.png", "El cost creix ~linealment amb k; l'accuracy es queda plana a partir del plateau (veure k_encadenat).")


def sift_figure():
    g = agg_cfg(w3_stage("img", 1))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    piv = g.pivot_table(index="sift_step", columns="sift_size", values="acc"); se = g.pivot_table(index="sift_step", columns="sift_size", values="se")
    im = axes[0].imshow(piv.values, cmap="viridis", aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]): axes[0].text(j, i, f"{piv.values[i, j]:.3f}\n±{se.values[i, j]:.3f}", ha="center", va="center", fontsize=8, color="w")
    axes[0].set_xticks(range(piv.shape[1])); axes[0].set_xticklabels(piv.columns); axes[0].set_yticks(range(piv.shape[0])); axes[0].set_yticklabels(piv.index)
    axes[0].set(xlabel="size (px del tros)", ylabel="step (px entre punts)", title="① Accuracy (k=1000)"); fig.colorbar(im, ax=axes[0])
    for st, d in g.groupby("sift_step"): d = d.sort_values("sift_size"); axes[1].errorbar(d.sift_size, d.acc, yerr=d.se, marker="o", capsize=3, label=f"step={int(st)}")
    axes[1].axhline(CHANCE, color="gray", ls=":"); axes[1].set(xlabel="size (px)", ylabel="Accuracy", title="② Efecte de size (rang complet 8–32 px)"); axes[1].grid(alpha=.3); axes[1].legend(fontsize=8)
    for sz, d in g.groupby("sift_size"): d = d.sort_values("sift_step"); axes[2].errorbar(d.sift_step, d.acc, yerr=d.se, marker="o", capsize=3, label=f"size={int(sz)}")
    axes[2].set(xlabel="step (px)", ylabel="Accuracy", title="③ Efecte de step (8–16 px)"); axes[2].grid(alpha=.3); axes[2].legend(fontsize=8)
    fig.suptitle("Imatge · SIFT dens: paràmetres (etapa 1, k=1000, RF)", fontsize=12)
    save(fig, SEC, "sift_parametres_img.png", "size és el paràmetre amb efecte clar (>2·EE entre 8 i 32 px); step 8–16 queda dins del soroll. Sobre 150 pistes de validation.")


def main():
    p = argparse.ArgumentParser(); p.add_argument("--feature", nargs="+", default=FEATURES, choices=FEATURES); a = p.parse_args()
    for f in a.feature:
        print(f"== sweep · {f}")
        safe(k_figure, f); safe(ranking_figure, f); safe(pareto_figure, f); safe(cost_figures, f)
        if f != "img": safe(window_figure, f); safe(overlap_figure, f)
    if "img" in a.feature: safe(sift_figure)


if __name__ == "__main__":
    main()
