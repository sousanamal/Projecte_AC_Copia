"""Gràfics finals de W4/test. Cada figura respon una pregunta concreta; gèneres sempre en el mateix ordre."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import settings as S

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
C_CV, C_VAL, C_TEST, C_OK, C_ERR = "#4C72B0", "#55A868", "#C44E52", "#4C72B0", "#C44E52"


def _save(fig, name):
    path = S.FIGURES / name
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_performance(cv, val_sum, test_sum, boot):
    """Pregunta: el test queda dins del que s'esperava per CV i validation? (punts = resultats individuals, ◆ = mitjana)"""
    fig, ax = plt.subplots(figsize=(7, 5))
    folds = np.array(cv["accuracy_per_fold"])
    jit = np.linspace(-0.12, 0.12, len(folds))
    ax.scatter(0 + jit, folds, color=C_CV, alpha=0.6, s=40, label="CV: cada fold (n≈170)")
    ax.errorbar([0], [cv["accuracy_mitjana"]], yerr=[[cv["accuracy_mitjana"] - cv["min_fold"]], [cv["max_fold"] - cv["accuracy_mitjana"]]],
                fmt="D", color=C_CV, ms=9, capsize=6, label="CV: mitjana (barra = mín–màx dels folds)")
    ax.errorbar([1], [val_sum["accuracy"]], yerr=[[val_sum["accuracy"] - val_sum["wilson_low"]], [val_sum["wilson_high"] - val_sum["accuracy"]]],
                fmt="o", color=C_VAL, ms=9, capsize=6, label=f"Validation (n={val_sum['n']}, IC Wilson 95%)")
    ax.errorbar([2], [test_sum["accuracy"]], yerr=[[test_sum["accuracy"] - boot["ci_low"]], [boot["ci_high"] - test_sum["accuracy"]]],
                fmt="o", color=C_TEST, ms=9, capsize=6, label=f"Test (n={test_sum['n']}, IC bootstrap 95%)")
    for x, v in ((0, cv["accuracy_mitjana"]), (1, val_sum["accuracy"]), (2, test_sum["accuracy"])):
        ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(14, -3), fontsize=9)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["CV (5 folds,\ntrain+val)", "Validation\n(train→val)", "Test\n(no vist)"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.5, 0.95)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy de la mateixa configuració (MFCC, SVM) a CV, validation i test")
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, "01_comparacio_rendiment.png")


def plot_confusions(cm_val_norm, cm_test_norm, genres, acc_val, acc_test, n_val, n_test):
    """Pregunta: els errors del test són els mateixos que a validation? (mateix ordre, escala 0–1, normalitzat per files)"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    for ax, cm, title in ((axes[0], cm_val_norm, f"Validation (n={n_val}, accuracy {acc_val:.3f})"),
                          (axes[1], cm_test_norm, f"Test (n={n_test}, accuracy {acc_test:.3f})")):
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(genres)))
        ax.set_yticks(range(len(genres)))
        ax.set_xticklabels(genres, rotation=45, ha="right")
        ax.set_yticklabels(genres)
        ax.set_xlabel("Gènere predit")
        ax.set_ylabel("Gènere real")
        ax.set_title(title)
        ax.grid(False)
        for i in range(len(genres)):
            for j in range(len(genres)):
                if cm[i, j] > 0:
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="Fracció de la classe real (cada fila suma 1)")
    fig.suptitle("Matrius de confusió normalitzades per files: validation vs test (~15 pistes per gènere al test: estimacions sorolloses)")
    path = S.FIGURES / "02_matrius_confusio_val_test.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_confidence(df, cov, thr, genres):
    """Pregunta: l'SVM és més segur quan encerta? Hi ha errors amb marge alt? (marge relatiu, NO probabilitat)"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    ok, er = df[df.correcte], df[~df.correcte]
    rng = np.random.default_rng(0)
    ax.boxplot([ok.marge_ovr, er.marge_ovr], positions=[0, 1], widths=0.5, showfliers=False,
               medianprops=dict(color="black"))
    ax.scatter(rng.normal(0, 0.06, len(ok)), ok.marge_ovr, s=14, alpha=0.5, color=C_OK, label="encerts")
    xe = rng.normal(1, 0.06, len(er))
    is_hi = (er.marge_ovr >= thr).to_numpy()
    ax.scatter(xe, er.marge_ovr, s=22, alpha=0.7, color=C_ERR, label="errors")
    ax.scatter(xe[is_hi], er.marge_ovr.to_numpy()[is_hi], s=60, facecolors="none", edgecolors="black", label="error amb marge ≥ mediana dels encerts")
    ax.axhline(thr, ls="--", color="gray", lw=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Encerts (n={len(ok)})", f"Errors (n={len(er)})"])
    ax.set_ylabel("Marge OvR: 1r − 2n valor de decisió")
    ax.set_title("Marge de decisió segons l'encert")
    ax.legend(fontsize=7, loc="upper right")
    ax = axes[1]
    ax.plot(cov["cobertura"] * 100, cov["accuracy"], "o-", color=C_TEST)
    ax.axhline(df.correcte.mean(), ls="--", color="gray", label="accuracy global del test")
    ax.set_xlabel("% de pistes més segures retingudes")
    ax.set_ylabel("Accuracy sobre les retingudes")
    ax.invert_xaxis()
    ax.set_title("Si només ens fiem de les prediccions més segures")
    ax.legend(fontsize=8)
    ax = axes[2]
    g = df.groupby("real").agg(marge=("marge_ovr", "mean"), err=("correcte", lambda s: 1 - s.mean())).reindex(genres)
    ax.scatter(g.marge, g.err, color=C_TEST)
    for name, r in g.iterrows():
        ax.annotate(name, (r.marge, r.err), textcoords="offset points", xytext=(4, 3), fontsize=8)
    ax.set_xlabel("Marge mitjà (tots els encerts i errors del gènere)")
    ax.set_ylabel("Taxa d'error al test")
    ax.set_title("Incertesa per gènere (~15 pistes/gènere)")
    fig.suptitle("Confiança relativa de l'SVM (marges de decisió, no probabilitats calibrades) — test")
    return _save(fig, "03_confianca_prediccions.png")


def plot_pair_features(feat, test_df, feat_rows, a, b, cols_top):
    """Pregunta: els errors a→b s'assemblen més a b que a a? Per cada característica: distribució del gènere a (CSV),
    errors a→b (punts) i distribució del gènere b (CSV); punts grisos = encerts del test del gènere a."""
    n = len(cols_top)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.9 * nrow), squeeze=False)
    err = test_df[(~test_df.correcte) & (test_df.real == a) & (test_df.predit == b)]
    ok_a = test_df[(test_df.real == a) & test_df.correcte]
    rng = np.random.default_rng(1)
    for ax, c in zip(axes.ravel(), cols_top):
        ref_a = feat[(feat.label == a) & ~feat.filename.isin(err.filename)][c]
        ref_b = feat[feat.label == b][c]
        ax.boxplot([ref_a, ref_b], positions=[0, 2], widths=0.6, showfliers=False, medianprops=dict(color="black"))
        ax.scatter(0 + rng.normal(0, 0.07, len(ok_a)), ok_a[c], s=16, color="gray", alpha=0.6, label=f"{a} ben classificades (test)")
        ax.scatter(1 + rng.normal(0, 0.05, len(err)), err[c], s=42, color=C_ERR, marker="X", label=f"{a} → {b} (errors)")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f"{a}\n(referència)", f"errors\n{a}→{b}", f"{b}\n(referència)"])
        sep = feat_rows[(feat_rows.real == a) & (feat_rows.predit == b) & (feat_rows.caracteristica == c)].separacio_generes.iloc[0]
        ax.set_title(f"{c}  (separació {sep:.2f})", fontsize=9)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle(f"Errors {a} → {b} (n={len(err)}) respecte de les distribucions de {a} i {b} (features_30_sec.csv; caixes = tot el gènere)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path = S.FIGURES / f"04_acustica_{a}_a_{b}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_closeness_vs_margin(errors):
    """Pregunta complementària: els errors més segurs són també els més semblants acústicament al gènere predit?"""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(0, color="gray", lw=1)
    ax.scatter(errors.marge_ovr, errors.proximitat_al_predit, color=C_ERR, s=40)
    for r in errors.itertuples():
        ax.annotate(f"{r.real}→{r.predit}", (r.marge_ovr, r.proximitat_al_predit), textcoords="offset points", xytext=(3, 3), fontsize=6)
    ax.set_xlabel("Marge OvR de l'SVM (confiança relativa)")
    ax.set_ylabel("Distància al gènere real − distància al predit\n(>0: acústicament més a prop del predit)")
    ax.set_title("Errors del test: confiança del model vs proximitat acústica al gènere predit")
    return _save(fig, "05_confianca_vs_proximitat_acustica.png")
