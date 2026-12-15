"""CLASSIFICADORS · W2 vs W3.  Ús: python W3/BlocA/analisi_final/03_classifiers.py
Gràfics: W2 vs W3, hiperparàmetres (amb train i soroll), sensibilitat (per què varien tan poc), valor per defecte vs ajustat,
diferències aparellades entre característiques, F1 per gènere i matrius de confusió."""
import itertools
from _common import *

SEC = "classifiers"
ALL2 = {"random_forest": "Random Forest", "nb": "Gaussian NB", "knn": "kNN (k=5)", "logreg": "Reg. logística", "svm": "SVM-RBF"}


def best_params(f):
    m = read(W3R / "classifiers" / f / "metriques.csv")
    return {r.model: r.params for r in m.itertuples()}, m


def w2_clf(f):
    m = read(W2R / "classifiers" / f / "metriques.csv")
    out = {}
    if m is not None and "model" in m and "val_acc" in m:
        for r in m.itertuples():
            k = str(r.model).lower().replace(" ", "_")
            k = {"gaussiannb": "nb", "gaussian_nb": "nb", "naive_bayes": "nb", "kneighbors": "knn", "logistic_regression": "logreg", "svc": "svm", "svm_rbf": "svm", "randomforest": "random_forest"}.get(k, k)
            out[k] = float(r.val_acc)
    return out or W2_CLF[f]


def w2_vs_w3(feats):
    fig, axes = plt.subplots(1, len(feats), figsize=(6 * len(feats), 5.4), sharey=True); axes = np.atleast_1d(axes)
    for ax, f in zip(axes, feats):
        w2 = w2_clf(f); _, m = best_params(f); m = m.set_index("model"); x = np.arange(len(ALL2)); w = .38
        v2 = [w2.get(k, np.nan) for k in ALL2]; ax.bar(x - w / 2, v2, w, yerr=1.96 * binom_se(np.nan_to_num(v2), 150), capsize=3, color=W2C, alpha=.6, label="W2 (val. 150 pistes, IC 95%)")
        v3 = [m.val_acc.get(k, np.nan) for k in ALL2]; e3 = [m.val_acc_std.get(k, np.nan) for k in ALL2]
        ax.bar(x + w / 2, v3, w, yerr=e3, capsize=3, color=COL[f], label="W3 (K-fold 5, millor hiperparàm.; ± std folds)")
        for xx, a in zip(x - w / 2, v2): ax.text(xx, a + .03, f"{a:.2f}", ha="center", fontsize=7)
        for xx, a in zip(x + w / 2, v3):
            if a == a: ax.text(xx, a + .045, f"{a:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(list(ALL2.values()), rotation=25, fontsize=8); ax.set_ylim(0, 1); ax.axhline(CHANCE, color="gray", ls=":")
        ax.set_title(f"{NAME[f]}\nW3: {cfg_text(f)}", fontsize=9); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("Accuracy")
    fig.suptitle("Classificadors: W2 (5 models) vs W3 (3 finalistes ajustats)", fontsize=12)
    save(fig, SEC, "classificadors_W2_vs_W3.png", "kNN i NB es van descartar a W2 (12–21 punts pitjors). LogReg, SVM i RF queden dins del soroll entre ells a W2; a W3 (més pistes) RF queda clarament per sota de LogReg/SVM a MFCC i mel.")


def hyper_fig(f):
    c = read(W3R / "classifiers" / f / "cerca_hiperparametres.csv")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))

    def decor(ax, d, xc):
        b = d[d.rang_model == 1].iloc[0]
        ax.axhspan(b.val_acc - b.val_acc_std, b.val_acc + b.val_acc_std, color="green", alpha=.10, label="± std folds del millor")
        ax.scatter([b[xc]], [b.val_acc], s=220, facecolors="none", edgecolors="red", lw=2, zorder=5, label=f"millor: {b.params}")
        df = d[d.es_default]
        if len(df): ax.scatter(df[xc].astype(float), df.val_acc, marker="X", s=90, color="k", zorder=6, label="valor per defecte de W2")
    ax = axes[0]; d = c[c.model == "logreg"].sort_values("C")
    ax.errorbar(d.C, d.val_acc, yerr=d.val_acc_std, marker="o", capsize=3, label="validació (± std 5 folds)"); ax.plot(d.C, d.train_acc, ":D", color="gray", label="train"); decor(ax, d, "C")
    ax.set_xscale("log"); ax.set(xlabel="C (inversa de la regularització, log)", title="Regressió logística"); ax.set_xticks(d.C); ax.set_xticklabels([f"{v:g}" for v in d.C]); ax.minorticks_off()
    ax = axes[1]; d = c[c.model == "random_forest"]
    for i, (mf, dd) in enumerate(d.groupby(d.max_features.astype(str))):
        dd = dd.sort_values("min_samples_leaf"); ax.errorbar(dd.min_samples_leaf, dd.val_acc, yerr=dd.val_acc_std, marker="o", capsize=3, color=f"C{i}", label=f"val · max_features={mf}"); ax.plot(dd.min_samples_leaf, dd.train_acc, ":D", color=f"C{i}", alpha=.5)
    decor(ax, d, "min_samples_leaf"); ax.set(xlabel="min_samples_leaf (fulles més grans = més regularització)", title="Random Forest (punteig = train)"); ax.set_xticks([1, 3, 5])
    ax = axes[2]; d = c[c.model == "svm"]
    for i, (C, dd) in enumerate(d.groupby("C")):
        dd = dd.sort_values("gamma_f"); ax.errorbar(dd.gamma_f, dd.val_acc, yerr=dd.val_acc_std, marker="o", capsize=3, color=f"C{i}", label=f"val · C={C:g}"); ax.plot(dd.gamma_f, dd.train_acc, ":D", color=f"C{i}", alpha=.5)
    decor(ax, d, "gamma_f"); ax.set_xscale("log"); ax.set(xlabel="f (gamma = f/d, log; f gran = nucli més local)", title="SVM-RBF (punteig = train)"); ax.set_xticks(sorted(d.gamma_f.unique())); ax.set_xticklabels([f"{v:g}" for v in sorted(d.gamma_f.unique())]); ax.minorticks_off()
    for ax in axes: ax.set_ylim(.4, 1.02); ax.set_ylabel("Accuracy (mitjana dels 5 folds)"); ax.grid(alpha=.3); ax.legend(fontsize=6.5, loc="lower right", ncol=1)
    fig.suptitle(f"{NAME[f]} · cerca d'hiperparàmetres (validació creuada) · BoAW: {cfg_text(f)}", fontsize=12)
    save(fig, SEC, f"hiperparametres_{f}.png", "Línia contínua = validació, punteig = train. Gairebé tota la graella té train≈1.0: només canvia la validació quan el model s'infraajusta (C=1 amb gamma petita a SVM, C=0.001 a LogReg).")


def sensitivity_fig(feats):
    fig = plt.figure(figsize=(17, 9.5)); gs = fig.add_gridspec(2, len(feats)); cm = {"logreg": "tab:blue", "random_forest": "tab:green", "svm": "tab:red"}
    rows = []
    for j, f in enumerate(feats):
        c = read(W3R / "classifiers" / f / "cerca_hiperparametres.csv"); ax = fig.add_subplot(gs[0, j])
        for m, d in c.groupby("model"): ax.scatter(d.train_acc, d.val_acc, color=cm[m], s=45, alpha=.8, label=MODELS[m])
        ax.axvspan(.95, 1.005, color="gold", alpha=.15); ax.text(.975, ax.get_ylim()[0] + .01 if False else .42, "model que\nmemoritza el train", ha="center", fontsize=8)
        ax.set(xlabel="accuracy de train", ylabel="accuracy de validació", title=f"{NAME[f]}", xlim=(.55, 1.01), ylim=(.4, .85)); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower left")
        for m, d in c.groupby("model"):
            reg = d[d.train_acc >= .95]; rows.append((f, m, d.val_acc.max() - d.val_acc.min(), reg.val_acc.max() - reg.val_acc.min() if len(reg) > 1 else np.nan, d.val_acc_std.mean()))
    ax = fig.add_subplot(gs[1, :]); r = pd.DataFrame(rows, columns=["f", "m", "tot", "mem", "std"]); x = np.arange(len(r)); w = .38
    ax.bar(x - w / 2, r.tot * 100, w, color="tab:gray", label="rang de TOTA la graella (inclou models infraajustats)")
    ax.bar(x + w / 2, r.mem * 100, w, color=[cm[m] for m in r.m], label="rang només entre valors amb train ≥ 0.95")
    ax.plot(x, r["std"] * 100 * 2, "k_", ms=22, mew=2, label="2 × std entre folds (soroll)")
    ax.set_xticks(x); ax.set_xticklabels([f"{NAME[a].split(' ')[0]}\n{MODELS[b]}" for a, b in zip(r.f, r.m)], fontsize=8); ax.set(ylabel="punts d'accuracy", title="Sensibilitat: quant canvia l'accuracy en moure els hiperparàmetres?"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8)
    save(fig, SEC, "sensibilitat_hiperparametres.png", "Per què varien tan poc? Amb 849 pistes i 1000–3000 dimensions tots els models arriben a train≈1.0; la regularització només importa quan treu capacitat (SVM C=1 / gamma petita). El sostre l'imposa la representació BoAW, no l'ajust del classificador.")


def default_vs_tuned(feats):
    fig, axes = plt.subplots(1, len(feats), figsize=(6 * len(feats), 5.2), sharey=True); axes = np.atleast_1d(axes)
    for ax, f in zip(axes, feats):
        m = read(W3R / "classifiers" / f / "metriques.csv"); c = read(W3R / "classifiers" / f / "cerca_hiperparametres.csv"); x = np.arange(len(m)); w = .38
        sd = [c[(c.model == r.model) & (c.es_default)].val_acc_std.iloc[0] for r in m.itertuples()]
        ax.bar(x - w / 2, m.default_val_acc, w, yerr=sd, capsize=3, color="gray", label="valor per defecte (W2)")
        ax.bar(x + w / 2, m.val_acc, w, yerr=m.val_acc_std, capsize=3, color=COL[f], label="millor valor (W3)")
        for xx, r in zip(x, m.itertuples()):
            ax.text(xx, max(r.val_acc, r.default_val_acc) + .06, f"Δ={r.millora_vs_default_pts:+.1f} pts\n{r.veredicte_vs_default}", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([f"{r.model_nom}\n{r.params}" for r in m.itertuples()], fontsize=6.5); ax.set_ylim(0, 1.0); ax.set_title(NAME[f]); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("Accuracy (mitjana ± std 5 folds)")
    save(fig, SEC, "default_vs_ajustat.png", "L'ajust d'hiperparàmetres aporta ≤ 1–2 punts excepte SVM-RBF a log-mel (+4.5, perquè gamma=1/d era massa gran). La mitjana del valor triat és lleugerament optimista.")


def paired_fig(feats):
    bp = {f: best_params(f)[0] for f in feats}
    fr = {f: read(W3R / "classifiers" / f / "resultats_folds.csv") for f in feats}
    pairs = list(itertools.combinations(feats, 2)); fig, axes = plt.subplots(1, len(pairs), figsize=(5.8 * len(pairs), 5)); axes = np.atleast_1d(axes)
    for ax, (a, b) in zip(axes, pairs):
        for i, m in enumerate(MODELS):
            sa = fr[a][(fr[a].model == m) & (fr[a].params == bp[a][m])].sort_values("fold").val_acc.values
            sb = fr[b][(fr[b].model == m) & (fr[b].params == bp[b][m])].sort_values("fold").val_acc.values
            d = (sa - sb) * 100; se = d.std(ddof=1) / np.sqrt(len(d))
            ax.scatter(np.full(len(d), i), d, color="k", s=18, zorder=3); ax.errorbar([i], [d.mean()], yerr=[2 * se], fmt="s", color="tab:red", ms=9, capsize=6, lw=2, zorder=4)
            ax.text(i, ax.get_ylim()[1] if False else d.max() + 1.2, f"{(d > 0).sum()}/{len(d)} folds", ha="center", fontsize=8)
        ax.axhline(0, color="k", lw=1); ax.set_xticks(range(3)); ax.set_xticklabels(list(MODELS.values()), fontsize=8)
        ax.set(ylabel=f"Δ accuracy per fold (punts): {NAME[a].split(' ')[0]} − {NAME[b].split(' ')[0]}", title=f"{NAME[a].split(' ')[0]} vs {NAME[b].split(' ')[0]}"); ax.grid(axis="y", alpha=.3)
    fig.suptitle("Diferències aparellades entre característiques (mateixos 5 folds, millor hiperparàm. de cada model)", fontsize=11)
    save(fig, SEC, "diferencies_aparellades_caracteristiques.png", "Punts = un fold; quadrat vermell = mitjana ± 2·EE. Si l'interval creua 0 no es pot dir que una característica sigui millor. Cada característica té la seva pròpia millor configuració BoAW.")


def f1_fig(feats):
    cols = {}
    for f in feats:
        pc = read(W3R / "classifiers" / f / "metriques_per_classe.csv")
        for m, g in pc.groupby("model"): cols[f"{NAME[f].split(' ')[0]}\n{g.model.iloc[0].replace(' (millor)', '')}"] = g.set_index("genere").f1
    M = pd.DataFrame(cols); fig, ax = plt.subplots(figsize=(1.25 * len(M.columns) + 2, 5.5)); im = ax.imshow(M.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, fontsize=7, rotation=30, ha="right"); ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if M.values[i, j] < .6 else "k")
    ax.set_title("F1 per gènere (millor valor de cada model i característica; out-of-fold)"); fig.colorbar(im)
    save(fig, SEC, "f1_per_genere.png", "classical i metal són fàcils; rock, disco i reggae/hiphop són els gèneres difícils amb totes les característiques i models.")


def confusion_figs(feats):
    for f in feats:
        fig, axes = plt.subplots(2, 3, figsize=(17, 10.5)); has2 = False
        for j, m in enumerate(MODELS):
            for i, (path, wk) in enumerate([(W3R / "classifiers" / f / f"matriu_{m}.csv", "W3 (K-fold OOF, 849 pistes)"), (W2R / "classifiers" / f / f"matriu_{m}.csv", "W2 (validation, 150 pistes)")]):
                ax = axes[i, j]; d = read(path)
                if d is None: ax.axis("off"); ax.text(.5, .5, f"{wk}\nno hi ha matriu_{m}.csv", ha="center", transform=ax.transAxes); continue
                M = d.set_index(d.columns[0]); N = M.values / M.values.sum(1, keepdims=True); has2 |= i == 1
                ax.imshow(N, cmap="Blues", vmin=0, vmax=1)
                for a in range(N.shape[0]):
                    for b in range(N.shape[1]): ax.text(b, a, f"{N[a, b]:.2f}", ha="center", va="center", fontsize=6.5, color="w" if N[a, b] > .5 else "k")
                ax.set_xticks(range(len(M.columns))); ax.set_xticklabels(M.columns, rotation=60, fontsize=7); ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index, fontsize=7)
                ax.set_title(f"{MODELS[m]} · {wk}\naccuracy = {np.trace(M.values) / M.values.sum():.3f}", fontsize=9); ax.set_xlabel("predit"); ax.set_ylabel("real")
        fig.suptitle(f"{NAME[f]} · matrius de confusió normalitzades per fila (recall)", fontsize=12)
        save(fig, SEC, f"matrius_confusio_{f}.png", "Fila = gènere real; la diagonal és el recall. Fila superior W3 (millor hiperparàmetre), inferior W2 si existeix a W2/results/classifiers.")


def main():
    feats = [f for f in FEATURES if (W3R / "classifiers" / f / "metriques.csv").exists()]
    print("== classificadors", feats)
    for fn in (w2_vs_w3, sensitivity_fig, default_vs_tuned, paired_fig, f1_fig, confusion_figs): safe(fn, feats)
    for f in feats: safe(hyper_fig, f)


if __name__ == "__main__":
    main()
