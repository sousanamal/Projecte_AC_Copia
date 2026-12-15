"""CONFIANÇA · W2 vs W3.  Ús: python W3/BlocA/analisi_final/02_confidence.py
W2: 150 pistes de validation, RF. W3: prediccions out-of-fold sobre 849 pistes (K-fold), RF. Només llegeix els CSV de resultats."""
from _common import *

SEC = "confidence"
KEYS = ["top1", "top2", "top3"]


def load(f):
    w3 = read(W3R / "confidence" / f / "resum.csv"); w2 = read(W2R / "confidence" / f / "resum.csv")
    if w3 is None: raise FileNotFoundError(f"Falta W3 confidence/{f}/resum.csv")
    r3 = w3.iloc[0].to_dict()
    r2 = w2.iloc[0].to_dict() if w2 is not None else dict(W2_CONF[f], n_oof=150)
    r2.setdefault("n_oof", 150)
    return r2, r3, w2 is not None


def topk_fig(feats):
    fig, axes = plt.subplots(1, len(feats), figsize=(5.6 * len(feats), 5.2), sharey=True); axes = np.atleast_1d(axes)
    for ax, f in zip(axes, feats):
        r2, r3, real2 = load(f); x = np.arange(3); w = .38
        for i, (r, l, c) in enumerate([(r2, "W2 (val. 150 pistes)", W2C), (r3, f"W3 (K-fold, {int(r3['n_oof'])} pistes OOF)", COL[f])]):
            v = np.array([r[k] for k in KEYS]); e = 1.96 * binom_se(v, r["n_oof"])
            b = ax.bar(x + (i - .5) * w, v, w, yerr=e, capsize=3, color=c, alpha=.85 if i else .6, label=l)
            for xx, vv in zip(x + (i - .5) * w, v): ax.text(xx, vv + .035, f"{vv:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(["Top-1", "Top-2", "Top-3"]); ax.set_ylim(0, 1.12); ax.axhline(CHANCE, color="gray", ls=":")
        ax.set_title(f"{NAME[f]}\nW3: {cfg_text(f)}", fontsize=9); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("Accuracy (barres = IC 95% binomial)")
    fig.suptitle("Top-k: la llista de 2–3 gèneres recupera gairebé tots els errors (RF)", fontsize=12)
    save(fig, SEC, "topk_W2_vs_W3.png", "Les barres d'W3 són més curtes perquè s'avaluen 849 pistes en lloc de 150. Mateixa conclusió en les dues setmanes: top-3 ≈ 90–96% a l'àudio.")


def calib_fig(feats):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    x = np.arange(len(feats)); w = .2
    for j, (k, l) in enumerate([("conf_quan_encerta", "confiança quan encerta"), ("conf_quan_falla", "confiança quan falla")]):
        for i, wk in enumerate(["W2", "W3"]):
            v = [load(f)[i][k] for f in feats]
            axes[0].bar(x + (j * 2 + i - 1.5) * w, v, w, color=W2C if i == 0 else None, alpha=.6 if i == 0 else .9, edgecolor="k", hatch="" if j == 0 else "//", label=f"{wk}: {l}")
    axes[0].set_xticks(x); axes[0].set_xticklabels([NAME[f] for f in feats], fontsize=8); axes[0].set_ylim(0, .8); axes[0].set(ylabel="probabilitat de la classe triada", title="① Confiança del RF"); axes[0].legend(fontsize=6.5); axes[0].grid(axis="y", alpha=.3)
    for i, wk in enumerate(["W2", "W3"]):
        v = [load(f)[i]["ece"] for f in feats]; axes[1].bar(x + (i - .5) * .38, v, .38, color=W2C if i == 0 else "tab:red", alpha=.8, label=wk)
        for xx, vv in zip(x + (i - .5) * .38, v): axes[1].text(xx, vv + .005, f"{vv:.2f}", ha="center", fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels([NAME[f] for f in feats], fontsize=8); axes[1].set(ylabel="ECE (error de calibratge esperat)", title="② Calibratge: RF sota-confiat (ECE ≈ 0.2–0.27)"); axes[1].legend(); axes[1].grid(axis="y", alpha=.3)
    for i, wk in enumerate(["W2", "W3"]):
        v = [load(f)[i]["segona_opcio_correcta_quan_falla"] for f in feats]; axes[2].bar(x + (i - .5) * .38, v, .38, color=W2C if i == 0 else "tab:green", alpha=.8, label=wk)
        for xx, vv in zip(x + (i - .5) * .38, v): axes[2].text(xx, vv + .01, f"{vv:.0%}", ha="center", fontsize=8)
    axes[2].set_xticks(x); axes[2].set_xticklabels([NAME[f] for f in feats], fontsize=8); axes[2].set(ylabel="% d'errors on la 2a opció és la bona", title="③ Quan falla, sovint «gairebé encerta»"); axes[2].legend(); axes[2].grid(axis="y", alpha=.3)
    save(fig, SEC, "calibratge_W2_vs_W3.png", "ECE = diferència mitjana entre confiança i accuracy real per trams. Que sigui alt vol dir que les probabilitats del RF ordenen bé però no són probabilitats reals (cal calibrar: isotònica/Platt).")


def pairs_fig(feats):
    fig, axes = plt.subplots(1, len(feats), figsize=(5.8 * len(feats), 5.4)); axes = np.atleast_1d(axes)
    for ax, f in zip(axes, feats):
        p3 = read(W3R / "confidence" / f / "parelles_confoses.csv"); p2 = read(W2R / "confidence" / f / "parelles_confoses.csv")
        if p3 is None: continue
        t = p3.head(8).iloc[::-1]; lab_ = [f"{a} → {b}" for a, b in zip(t.real, t.predit)]
        ax.barh(range(len(t)), t.percent_errors * 100, color=COL[f], alpha=.85, label="W3 (849 pistes OOF)")
        if p2 is not None:
            d = {(a, b): v for a, b, v in zip(p2.real, p2.predit, p2.percent_errors)}
            ax.scatter([d.get((a, b), np.nan) * 100 for a, b in zip(t.real, t.predit)], range(len(t)), marker="D", color="k", zorder=3, label="W2 (150 pistes)")
        ax.set_yticks(range(len(t))); ax.set_yticklabels(lab_, fontsize=8); ax.set(xlabel="% del total d'errors", title=f"{NAME[f]}\nparelles real → predit més confoses"); ax.grid(axis="x", alpha=.3); ax.legend(fontsize=7)
    save(fig, SEC, "parelles_confoses.png", "Els errors se centren en gèneres propers (rock↔disco, hiphop↔reggae, jazz→classical): el problema és la frontera entre estils, no el model.")


def main():
    feats = [f for f in FEATURES if (W3R / "confidence" / f / "resum.csv").exists()]
    print("== confidence", feats)
    for fn in (topk_fig, calib_fig, pairs_fig): safe(fn, feats)


if __name__ == "__main__":
    main()
