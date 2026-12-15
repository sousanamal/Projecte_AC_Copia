"""COMPARACIÓ · per què MFCC guanya en un gràfic i log-mel en un altre; soroll i poder estadístic; taula de decisió.
Ús: python W3/BlocA/analisi_final/04_comparison.py"""
from _common import *

SEC = "comparison"


def stage_best(f):
    g = pd.concat([agg_cfg(w3_stage(f, 1)), agg_cfg(w3_stage(f, 2))]).drop_duplicates(CFG + ["k"]).reset_index(drop=True); return g.loc[g.acc.idxmax()], g


def protocols(feats):
    P = {}                                                                         # protocol -> feature -> (valor, error)
    P["W2 · validation 150 pistes\nRF, millor config. de cada una"] = {f: (W2_BEST[f]["acc"], 1.96 * float(binom_se(W2_BEST[f]["acc"], 150))) for f in feats}
    P["W3 · escombrat, validation 150 pistes\nRF, millor de ~25 configuracions"] = {f: (stage_best(f)[0].acc, 1.96 * stage_best(f)[0].se) for f in feats}
    k = {f: read(W3R / "classifiers" / f / "metriques.csv").set_index("model") for f in feats}
    P["W3 · K-fold 5 (849 pistes)\nRF ajustat"] = {f: (k[f].val_acc["random_forest"], 1.96 * k[f].val_acc_std["random_forest"] / np.sqrt(5)) for f in feats}
    P["W3 · K-fold 5 (849 pistes)\nmillor classificador"] = {f: (k[f].val_acc.max(), 1.96 * k[f].val_acc_std[k[f].val_acc.idxmax()] / np.sqrt(5)) for f in feats}
    return P


def why_diverge(feats):
    P = protocols(feats); fig, ax = plt.subplots(figsize=(14, 6.4)); n = len(P); x = np.arange(n); w = .8 / len(feats)
    for i, f in enumerate(feats):
        v = [P[p][f][0] for p in P]; e = [P[p][f][1] for p in P]
        ax.bar(x + (i - (len(feats) - 1) / 2) * w, v, w, yerr=e, capsize=3, color=COL[f], label=NAME[f])
        for xx, vv in zip(x + (i - (len(feats) - 1) / 2) * w, v): ax.text(xx, vv + .03, f"{vv:.3f}", ha="center", fontsize=7.5)
    for j, p in enumerate(P):
        if "mfcc" in feats and "mel" in feats:
            d = P[p]["mel"][0] - P[p]["mfcc"][0]; ax.text(j, .03, f"mel − MFCC\n{d * 100:+.1f} pts", ha="center", fontsize=8.5, bbox=dict(fc="w", alpha=.85), color="tab:orange" if d > 0 else "tab:blue")
    ax.set_xticks(x); ax.set_xticklabels(list(P), fontsize=8); ax.set_ylim(0, 1.0); ax.axhline(CHANCE, color="gray", ls=":", label="atzar")
    ax.set(ylabel="Accuracy (barres = IC 95%)", title="Per què en un gràfic guanya MFCC i en un altre log-mel? Perquè cada gràfic mesura una cosa diferent"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, ncol=4, loc="upper right")
    save(fig, SEC, "per_que_mfcc_o_mel.png",
         "01_millor_per_caracteristica: màxim de ~25 configuracions amb UNA validació de 150 pistes i RF (optimisme per escollir el màxim + soroll ±7 pts). comparacio.png: K-fold sobre 849 pistes i el millor classificador de cada característica. "
         "La diferència mel−MFCC canvia de signe però sempre és dins del soroll: no hi ha un mètode millor demostrable.")


def forest(feats):
    fs = [f for f in ("mfcc", "mel") if f in feats]
    fig, axes = plt.subplots(1, len(fs) + 1, figsize=(6.5 * (len(fs) + 1), 6.2))
    for ax, f in zip(axes, fs):
        _, g = stage_best(f); g = g.sort_values("acc", ascending=False).head(14).reset_index(drop=True); b = g.iloc[0]
        d = g.acc - b.acc; e = 2 * np.sqrt(g.se ** 2 + b.se ** 2)
        for i in range(len(g)): ax.errorbar(d[i] * 100, len(g) - 1 - i, xerr=e[i] * 100, fmt="o", color="tab:red" if i == 0 else COL[f], capsize=3)
        ax.axvline(0, color="k", lw=1); ax.set_yticks(range(len(g))); ax.set_yticklabels([lab(f, r, True) for r in g.iloc[::-1].itertuples()], fontsize=7)
        ax.set(xlabel="Δ vs millor (punts) ± 2·EE(Δ)", title=f"{NAME[f]}: 14 millors configuracions\ntotes les barres creuen 0 → indistingibles"); ax.grid(alpha=.3)
    ax = axes[-1]; n = np.array([100, 150, 300, 500, 849, 1000, 2000]); mde = 2 * np.sqrt(2 * .72 * .28 / n) * 100
    ax.plot(n, mde, "o-", color="tab:purple"); ax.set_xscale("log")
    for xx, yy in zip(n, mde): ax.annotate(f"{yy:.1f}", (xx, yy), xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.axvline(150, color="gray", ls="--"); ax.axvline(849, color="gray", ls="--"); ax.text(150, mde.max() * .9, " validation\n 150", fontsize=8); ax.text(849, mde.max() * .9, " K-fold OOF\n 849", fontsize=8)
    ax.set(xlabel="pistes avaluades (log)", ylabel="diferència mínima detectable (punts)", title="Poder estadístic: quant ha de valdre una diferència per ser real"); ax.grid(alpha=.3)
    save(fig, SEC, "soroll_i_poder_estadistic.png", "Amb 150 pistes només es detecten diferències > ~7 punts; amb 849, > ~3. Que no hi hagi diferència detectable NO és «no analitzable»: és el resultat i justifica triar per cost.")


def decision_table(feats):
    rows = []
    for f in [x for x in ("mfcc", "mel") if x in feats]:
        b, g = stage_best(f); thr = b.acc - 2 * np.sqrt(2) * b.se; ins = g[g.acc >= thr].dropna(subset=["temps"]); ch = ins.loc[ins.temps.idxmin()]
        c = g[(g.n_fft == CHOSEN["n_fft"]) & np.isclose(g.overlap, CHOSEN["overlap"])]
        cc = c.loc[c.acc.idxmax()] if len(c) else None
        rank = int((g.acc > cc.acc).sum() + 1) if cc is not None else None
        rows.append([NAME[f], f"{lab(f, b, True)}\n{b.acc:.3f} · {b.temps:.0f}s", f"{lab(f, ch, True)}\n{ch.acc:.3f} · {ch.temps:.0f}s ({ch.temps / b.temps:.0%} del temps)",
                     (f"{lab(f, cc, True)}\n{cc.acc:.3f} · {cc.temps:.0f}s · posició {rank}/{len(g)}\n" + ("dins del soroll" if cc.acc >= thr else "FORA del soroll")) if cc is not None else "no provada"])
    fig, ax = plt.subplots(figsize=(15, 1.9 + 1.2 * len(rows))); ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["Característica", "Millor accuracy (config, k)", "Més barata indistingible del millor", f"Escollida pel grup (n_fft={CHOSEN['n_fft']}, ov={CHOSEN['overlap']:.0%})"], loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 3.1)
    ax.set_title("Decisió final de finestra per criteri de cost (tot dins del soroll → es tria el més barat)", fontsize=12)
    save(fig, SEC, "taula_decisio_finestra.png", "Si la configuració escollida surt «FORA del soroll» o «no provada» (p. ex. log-mel 1024/25% no va passar a l'etapa 2), no es pot justificar amb aquestes dades: caldria provar-la o triar-ne una altra.")


def main():
    feats = [f for f in FEATURES if (W3R / "classifiers" / f / "metriques.csv").exists()]
    print("== comparison", feats)
    for fn in (why_diverge, forest, decision_table): safe(fn, feats)


if __name__ == "__main__":
    main()
