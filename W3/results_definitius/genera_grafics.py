"""Gràfics definitius W2 + W3 (Blocs A, B i C).

NOMÉS LLEGEIX els CSV ja generats a W2/results i W3/Bloc{A,B,C}/results; no en modifica ni en recalcula cap.
Escriu els PNG a W3/results_definitius/.

    python W3/results_definitius/genera_grafics.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W2 = ROOT / "W2" / "results"
A = ROOT / "W3" / "BlocA" / "results"
B = ROOT / "W3" / "BlocB" / "results"
C = ROOT / "W3" / "BlocC" / "results"
OUT = Path(__file__).resolve().parent

# Colors: una entitat = un color (MFCC, Log-Mel, SIFT). W2 vs W3 es distingeixen per marcador i traç.
COL = {"mfcc": "#257de0", "mel": "#f47230", "img": "#00b894"}
NOM = {"mfcc": "MFCC (20)", "mel": "Log-Mel (40)", "img": "Imatge · SIFT dens (128)"}
GRIS = "#8a8a8a"
TXT2 = "#666666"
W2_STYLE = dict(marker="s", ls="--", ms=7, lw=1.6, capsize=3)
W3_STYLE = dict(marker="o", ls="-", ms=8, lw=2.0, capsize=3)
N_VAL = 150  # pistes de validació (W2 i etapes del sweep de W3)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#999999",
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def cfg_json(path):
    """Alguns config.json es van desar en latin-1: es llegeixen tolerant la codificació."""
    import json
    raw = Path(path).read_bytes()
    try:
        return json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return json.loads(raw.decode("latin-1"))


def se(p, n=N_VAL):
    return np.sqrt(p * (1 - p) / n)


def nota(fig, text):
    fig.text(0.5, -0.02, text, ha="center", va="top", fontsize=8.5, color=TXT2, wrap=True)


def w2_sweep(f):
    return pd.read_csv(W2 / "sweep" / f / f"sweep_{f}.csv")


def w3_etapa(f, e):
    return pd.read_csv(A / "sweep" / f / f"etapa{e}_{f}.csv")


# ---------------------------------------------------------------------------------------------
# 01 · Corba contínua de k (W2: k=10..500, W3: k=200..3000), mateixa finestra a les dues setmanes
# ---------------------------------------------------------------------------------------------
def k_continu():
    # finestra comuna a W2 i a l'etapa 2 de W3 (Log-Mel 1024/25% no va passar a l'etapa 2 a W3)
    cfg = {"mfcc": (1024, 0.25), "mel": (1024, 0.5)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, f in zip(axes, ["mfcc", "mel"]):
        nfft, ov = cfg[f]
        d2 = w2_sweep(f).query("n_fft==@nfft and overlap==@ov").groupby("k").val_acc.agg(["mean", "std"])
        d3 = w3_etapa(f, 2).query("n_fft==@nfft and overlap==@ov").sort_values("k")
        lbl = f"fft={nfft}, ov={int(ov*100)}%"
        ax.errorbar(d2.index, d2["mean"], yerr=d2["std"], color=COL[f], alpha=0.75, **W2_STYLE,
                    label=f"W2 · {lbl} · mitjana ± std 3 llavors")
        ax.errorbar(d3.k, d3.val_acc, yerr=se(d3.val_acc), color=COL[f], **W3_STYLE,
                    label=f"W3 · {lbl} · ± error estàndard (150 pistes)")
        # franja de soroll al voltant del plateau (k >= 500)
        plat = pd.concat([d2["mean"][d2.index >= 500], d3.query("k >= 500").val_acc]).mean()
        e = se(plat)
        ax.axhspan(plat - e, plat + e, color=COL[f], alpha=0.10, lw=0)
        ax.axhline(plat, color=COL[f], lw=0.8, alpha=0.6)
        ax.text(11, plat + e + 0.004, f"plateau {plat:.3f} ± {e:.3f} (soroll)", fontsize=8.5, color=TXT2)
        ax.axvline(1000, color="#191919", ls=":", lw=1)
        ax.text(1060, 0.775, "k triada = 1000", fontsize=8.5, va="top")
        ax.axvspan(200, 500, color="#cccccc", alpha=0.25, lw=0)
        ax.text(315, 0.60, "rang comú\nW2 ∩ W3", ha="center", fontsize=7.5, color=TXT2)
        ax.set_xscale("log")
        ax.set_xticks([10, 50, 100, 200, 500, 1000, 2000, 3000])
        ax.set_xticklabels(["10", "50", "100", "200", "500", "1000", "", "3000"])
        ax.set_xlabel("k (mida del vocabulari, escala log)")
        ax.set_title(f"{NOM[f]} · {lbl}")
        ax.legend(loc="lower right", fontsize=8.5)
    axes[0].set_ylabel("Accuracy a validation (RF per defecte)")
    axes[0].set_ylim(0.44, 0.78)
    fig.suptitle("Efecte de k unint W2 (k = 10–500) i W3 (k = 200–3000): pujada fins a k ≈ 500 i plateau després",
                 fontsize=12, y=1.06)
    nota(fig, "Mateixa finestra a les dues setmanes; on se solapen (k = 200 i 500) les dues mesures coincideixen dins del soroll, "
              "per això es poden llegir com una sola corba. Log-Mel es mostra amb ov=50% perquè 1024/25% no va passar a l'etapa 2 de W3.")
    fig.savefig(OUT / "01_k_continu_W2_W3.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 02 · Corba contínua de n_fft (W3: 128..1024 a k=1000, W2: 512..4096 a k=500)
# ---------------------------------------------------------------------------------------------
def nfft_continu():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, f in zip(axes, ["mfcc", "mel"]):
        d2 = w2_sweep(f).query("k==500")
        g2 = d2.groupby(["n_fft", "overlap"]).val_acc.mean().unstack()  # mitjana de 3 llavors
        d3 = w3_etapa(f, 1)
        g3 = d3.pivot_table(index="n_fft", columns="overlap", values="val_acc")
        for g, st, lab in [(g2, W2_STYLE, "W2 · k=500 · ov 0–75%"), (g3, W3_STYLE, "W3 · k=1000 · ov 25–75%")]:
            m, lo, hi = g.mean(axis=1), g.min(axis=1), g.max(axis=1)
            ax.errorbar(m.index, m, yerr=[m - lo, hi - m], color=COL[f], alpha=1 if st is W3_STYLE else 0.75,
                        **st, label=f"{lab} (mitjana; barra = mín–màx entre solapaments)")
        ax.axvline(1024, color="#191919", ls=":", lw=1)
        ax.text(1080, 0.757, "n_fft triada = 1024", fontsize=8.5, va="top")
        ax.set_xscale("log", base=2)
        ticks = [128, 256, 512, 1024, 2048, 4096]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t}\n{1000*t/22050:.0f} ms" for t in ticks])
        ax.set_xlabel("n_fft (mida de la finestra; durada a 22 050 Hz)")
        ax.set_title(NOM[f])
        ax.legend(loc="lower left", fontsize=8.5)
    axes[0].set_ylabel("Accuracy a validation (RF per defecte)")
    axes[0].set_ylim(0.58, 0.76)
    fig.suptitle("Mida de finestra unint W3 (128–1024) i W2 (512–4096): pla fins a 1024, baixa a partir de 2048",
                 fontsize=12, y=1.06)
    nota(fig, "Cada punt és la mitjana sobre els solapaments provats. W2 i W3 usen k i particions diferents, "
              "però a 512 i 1024 (on se solapen) donen el mateix nivell. Soroll d'un punt ≈ ±3.7 pts (150 pistes).")
    fig.savefig(OUT / "02_nfft_continu_W2_W3.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 03 · Solapament: accuracy pla i cost que creix com 1/(1-ov)
# ---------------------------------------------------------------------------------------------
def solapament():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for ax, f in zip(axes[:2], ["mfcc", "mel"]):
        d2 = w2_sweep(f).query("k==500").groupby(["overlap", "n_fft"]).val_acc.mean().groupby("overlap")
        d3 = w3_etapa(f, 1).groupby("overlap").val_acc
        for g, st, lab in [(d2, W2_STYLE, "W2 · k=500 · n_fft 512–4096"), (d3, W3_STYLE, "W3 · k=1000 · n_fft 128–1024")]:
            m, lo, hi = g.mean(), g.min(), g.max()
            ax.errorbar(np.array(m.index) * 100, m, yerr=[m - lo, hi - m], color=COL[f],
                        alpha=1 if st is W3_STYLE else 0.75, **st, label=lab)
        ax.axvline(25, color="#191919", ls=":", lw=1)
        ax.set_xticks([0, 25, 50, 75])
        ax.set_xlabel("solapament (%)")
        ax.set_ylim(0.6, 0.75)
        ax.set_title(f"{NOM[f]} · accuracy")
        ax.legend(loc="lower right", fontsize=8.5)
    axes[0].set_ylabel("Accuracy a validation")
    ov = np.array([0, 25, 50, 75])
    rel = 1 / (1 - ov / 100)
    ax = axes[2]
    ax.bar(ov, rel, width=14, color=[GRIS, "#191919", GRIS, GRIS])
    for x, r in zip(ov, rel):
        ax.text(x, r + 0.08, f"×{r:.2f}", ha="center", fontsize=9)
    ax.set_xticks(ov)
    ax.set_xlabel("solapament (%)")
    ax.set_ylabel("frames per pista (relatiu a 0%)")
    ax.set_title("Cost: frames = 1 / (1 − solapament)")
    ax.set_ylim(0, 4.6)
    ax.grid(axis="x", visible=False)
    fig.suptitle("Solapament: cap efecte mesurable a l'accuracy, però el cost es multiplica", fontsize=12, y=1.06)
    nota(fig, "Punt = mitjana sobre les mides de finestra; barra = mín–màx. W2: rang entre solapaments ≤ 0.3 pts (MFCC) i ≤ 1.5 pts (Log-Mel), molt per sota del soroll (±3.7 pts). "
              "El 25% és el mínim que cobreix les vores atenuades de la finestra de Hann amb només ×1.33 frames.")
    fig.savefig(OUT / "03_solapament.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 04 · Cost computacional (panell dret d'e1_03_frames_temps): frames per pista vs temps
# ---------------------------------------------------------------------------------------------
def cost():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    mk = {0.25: "o", 0.5: "s", 0.75: "^"}
    blues = {128: "#84b9f3", 256: "#6aabf1", 512: "#2370cd", 1024: "#0e3d7e"}
    oranges = {128: "#f6b08c", 256: "#f8a47a", 512: "#e2591b", 1024: "#8a3205"}
    for ax, f, pal in zip(axes, ["mfcc", "mel"], [blues, oranges]):
        d = w3_etapa(f, 1)
        for _, r in d.iterrows():
            ax.scatter(r.frames_per_pista, r.temps_s, s=70, marker=mk[r.overlap], color=pal[r.n_fft],
                       edgecolor="white", linewidth=1.5, zorder=3)
        ch = d.query("n_fft==1024 and overlap==0.25").iloc[0]
        ax.scatter(ch.frames_per_pista, ch.temps_s, s=260, facecolor="none", edgecolor="#191919", lw=1.5, zorder=4)
        ax.annotate(f"triada: fft=1024, ov=25%\n{ch.frames_per_pista:.0f} frames · {ch.temps_s:.0f} s · acc {ch.val_acc:.3f}",
                    (ch.frames_per_pista, ch.temps_s), xytext=(15, 35), textcoords="offset points", fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", color="#191919", lw=0.8))
        best = d.sort_values("val_acc", ascending=False).iloc[0]
        ax.annotate(f"millor acc: fft={best.n_fft}, ov={int(best.overlap*100)}%\n"
                    f"{best.frames_per_pista:.0f} frames · {best.temps_s:.0f} s · acc {best.val_acc:.3f}",
                    (best.frames_per_pista, best.temps_s), xytext=(10, 30), textcoords="offset points", fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", color="#191919", lw=0.8))
        ax.set_xscale("log")
        ax.set_xlabel("frames (descriptors) per pista, escala log")
        ax.set_title(f"{NOM[f]} · k=1000 · RF per defecte")
        ax.set_ylim(0, d.temps_s.max() * 1.35)
    axes[0].set_ylabel("temps (s): K-Means + histogrames + RF")
    # llegenda de codificació (color = n_fft, marcador = solapament)
    grays = {128: "#c4c4c4", 256: "#9c9c9c", 512: "#666666", 1024: "#191919"}
    h = [plt.Line2D([], [], marker="o", ls="", color=grays[n], ms=8, label=f"n_fft={n}") for n in grays]
    h += [plt.Line2D([], [], marker=m, ls="", color=GRIS, ms=8, label=f"ov={int(o*100)}%") for o, m in mk.items()]
    axes[1].legend(handles=h, loc="upper left", fontsize=8.5, ncol=2, title="to (clar → fosc) = n_fft · forma = solapament",
                   title_fontsize=8.5)
    fig.suptitle("Cost de cada finestra (etapa 1 de W3): menys frames → menys temps, amb accuracy dins del soroll",
                 fontsize=12, y=1.06)
    nota(fig, "Frames per pista = 30 s · 22 050 Hz / hop, amb hop = n_fft·(1 − solapament): és determinista. "
              "El temps és d'una sola execució i té soroll de màquina (p. ex. Log-Mel 128/75%).")
    fig.savefig(OUT / "04_cost_frames_temps.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 05 · MFCC vs Log-Mel: per què els dos gràfics antics semblaven contradir-se
# ---------------------------------------------------------------------------------------------
def mfcc_vs_mel():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [0.8, 1.2]})
    ax = axes[0]
    rows = []
    for f in ["mfcc", "mel"]:
        d = w3_etapa(f, 2)
        b = d.sort_values("val_acc", ascending=False).iloc[0]
        rows.append((f, b, d.val_acc.mean(), d.val_acc.std()))
    x = np.arange(2)
    for i, (f, b, m, s) in enumerate(rows):
        ax.errorbar(i - 0.12, b.val_acc, yerr=se(b.val_acc), fmt="o", color=COL[f], ms=9, capsize=4,
                    label="màxim de 25 configuracions" if i == 0 else None)
        ax.text(i - 0.12, b.val_acc + 0.045, f"{b.val_acc:.3f}\nfft={b.n_fft}, ov={int(b.overlap*100)}%, k={b.k}",
                ha="center", fontsize=8)
        ax.errorbar(i + 0.12, m, yerr=s, fmt="D", color=COL[f], mfc="white", ms=8, capsize=4,
                    label="mitjana de les 25 (± std)" if i == 0 else None)
        ax.text(i + 0.2, m, f"{m:.3f}", ha="left", fontsize=8, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([NOM["mfcc"], NOM["mel"]])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0.6, 0.82)
    ax.set_ylabel("Accuracy")
    ax.set_title("① Sweep W3: UNA validació de 150 pistes, RF per defecte\n(és el que mostrava 01_millor_per_caracteristica)")
    ax.legend(loc="lower center", fontsize=8.5)

    ax = axes[1]
    fol = {f: pd.read_csv(A / "classifiers" / f / "resultats_folds.csv") for f in ["mfcc", "mel"]}
    met = {f: pd.read_csv(A / "classifiers" / f / "metriques.csv").set_index("model") for f in ["mfcc", "mel"]}
    models = [("logreg", "Reg. logística"), ("svm", "SVM-RBF"), ("random_forest", "Random Forest")]
    w = 0.35
    for j, (m, nom) in enumerate(models):
        acc = {}
        for k, f in enumerate(["mfcc", "mel"]):
            r = met[f].loc[m]
            v = fol[f].query("model==@m and params==@r.params").sort_values("fold").val_acc.values
            acc[f] = v
            ax.bar(j + (k - 0.5) * w, v.mean(), w * 0.92, color=COL[f], label=NOM[f] if j == 0 else None)
            ax.errorbar(j + (k - 0.5) * w, v.mean(), yerr=v.std(ddof=1), color="#191919", capsize=3, lw=1)
            ax.text(j + (k - 0.5) * w, 0.405, r.params.replace("max_features", "mf").replace("min_samples_leaf", "msl")
                    .replace("gamma_f", "γ·d"), rotation=90, ha="center", va="bottom", fontsize=7.5, color="white")
        dlt = acc["mfcc"] - acc["mel"]
        ax.text(j, max(acc["mfcc"].mean(), acc["mel"].mean()) + 0.045,
                f"Δ = {100*dlt.mean():+.1f} ± {100*dlt.std(ddof=1)/np.sqrt(5):.1f} pts\nMFCC guanya {int((dlt > 0).sum())}/5 folds",
                ha="center", fontsize=8.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for _, n in models])
    ax.set_ylim(0.4, 0.86)
    ax.set_ylabel("Accuracy (mitjana ± std de 5 folds, 849 pistes)")
    ax.set_title("② Classificadors ajustats amb 5-fold aparellat\n(és el que mostrava comparacio.png)")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("MFCC vs Log-Mel: el «guanyador» del sweep és un màxim sorollós; amb 5-fold aparellat MFCC guanya amb els 3 classificadors",
                 fontsize=12, y=1.06)
    nota(fig, "① Triar el màxim de 25 mesures sorolloses (±3.6 pts cadascuna) premia la sort (biaix del guanyador); de mitjana, MFCC i Log-Mel empaten. "
              "② Mateixos folds per a les dues representacions: Δ = diferència aparellada (± error estàndard sobre 5 folds). "
              "Configuració del 5-fold: MFCC fft=256, ov=50%, k=3000; Log-Mel fft=256, ov=50%, k=2000. L'eix comença a 0.4.")
    fig.savefig(OUT / "05_mfcc_vs_logmel.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 06 · Classificadors: paràmetres per defecte (W2) vs millor ajustat (W3), mateix 5-fold
# ---------------------------------------------------------------------------------------------
def default_vs_ajustat():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    models = [("logreg", "Reg. logística"), ("svm", "SVM-RBF"), ("random_forest", "Random Forest")]
    abbr = lambda s: s.replace("max_features", "mf").replace("min_samples_leaf", "msl").replace("gamma_f", "γ·d")
    for ax, f in zip(axes, ["mfcc", "mel", "img"]):
        met = pd.read_csv(A / "classifiers" / f / "metriques.csv").set_index("model")
        cfg = cfg_json(A / "classifiers" / f / "config.json")
        cerca = pd.read_csv(A / "classifiers" / f / "cerca_hiperparametres.csv")
        for j, (m, nom) in enumerate(models):
            r = met.loc[m]
            dflt = cerca.query("model==@m and params==@r.default_W2").iloc[0]
            ax.errorbar(j - 0.13, dflt.val_acc, yerr=dflt.val_acc_std, fmt="s", color=GRIS, ms=8, capsize=3,
                        label="per defecte (paràmetres de W2)" if j == 0 else None)
            ax.errorbar(j + 0.13, r.val_acc, yerr=r.val_acc_std, fmt="o", color=COL[f], ms=9, capsize=3,
                        label="millor ajustat (W3)" if j == 0 else None)
            ax.text(j, 0.505, f"def: {abbr(r.default_W2)}\naj.: {abbr(r.params)}", ha="center", fontsize=7.5, color=TXT2)
            ax.text(j, max(dflt.val_acc + dflt.val_acc_std, r.val_acc + r.val_acc_std) + 0.008,
                    f"{r.millora_vs_default_pts:+.1f} pts", ha="center", fontsize=8.5)
        conf = (f"step={cfg['sift_step']}, size={cfg['sift_size']}, k={cfg['k']}" if f == "img"
                else f"fft={cfg['n_fft']}, ov={int(cfg['overlap']*100)}%, k={cfg['k']}")
        ax.set_title(f"{NOM[f]}\n{conf}")
        ax.set_xticks(range(3))
        ax.set_xticklabels([n for _, n in models])
        ax.set_xlim(-0.6, 2.6)
        ax.legend(loc="upper center", fontsize=8, ncol=2)
    axes[0].set_ylabel("Accuracy (mitjana ± std de 5 folds)")
    axes[0].set_ylim(0.49, 0.85)
    fig.suptitle("Ajust d'hiperparàmetres: guany ≤ 2 punts excepte SVM-RBF amb Log-Mel (+4.5) — el model importa més que l'ajust",
                 fontsize=12, y=1.06)
    nota(fig, "Default i ajustat s'avaluen amb els mateixos 5 folds (849 pistes de train+validation). γ·d: gamma = f/d (d = k). "
              "La mitjana del valor triat és lleugerament optimista (s'ha triat el màxim de la graella).")
    fig.savefig(OUT / "06_classificadors_default_vs_ajustat.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 07 · Sensibilitat als hiperparàmetres (MFCC): LogReg i RF plans, SVM-RBF no
# ---------------------------------------------------------------------------------------------
def sensibilitat():
    c = pd.read_csv(A / "classifiers" / "mfcc" / "cerca_hiperparametres.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1, 0.9, 1.2]})
    vmin, vmax = 0.48, 0.77
    ax = axes[0]
    lr = c.query("model=='logreg'").sort_values("C")
    ax.errorbar(lr.C, lr.val_acc, yerr=lr.val_acc_std, color=COL["mfcc"], **W3_STYLE, label="validació (5 folds)")
    ax.plot(lr.C, lr.train_acc, color=GRIS, marker="s", ls="--", label="train")
    ax.set_xscale("log")
    ax.set_ylim(vmin, 1.02)
    ax.set_xlabel("C (inversa de la regularització L2)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reg. logística: rang {100*(lr.val_acc.max()-lr.val_acc.min()):.1f} pts")
    ax.legend(loc="lower right", fontsize=8.5)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#9dc8f7", "#2370cd", "#0e3d7e"])

    def heat(ax, piv, title, xl, yl):
        im = ax.imshow(piv.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                        color="white" if v > 0.6 else "#191919")
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels(piv.index)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.grid(False)
        return im

    rf = c.query("model=='random_forest'").copy()
    piv = rf.pivot_table(index="min_samples_leaf", columns="max_features", values="val_acc")[["sqrt", "0.1", "0.3"]]
    piv.index = piv.index.astype(int)
    heat(axes[1], piv, f"Random Forest: rang {100*(rf.val_acc.max()-rf.val_acc.min()):.1f} pts", "max_features", "min_samples_leaf")
    sv = c.query("model=='svm'")
    piv = sv.pivot_table(index="C", columns="gamma_f", values="val_acc")
    piv.index = piv.index.astype(int)
    im = heat(axes[2], piv, f"SVM-RBF: rang {100*(sv.val_acc.max()-sv.val_acc.min()):.1f} pts", "gamma = f / d  (f)", "C")
    fig.colorbar(im, ax=axes[2], fraction=0.046, label="accuracy (5 folds)")
    fig.suptitle("Sensibilitat als hiperparàmetres (MFCC, fft=256, ov=50%, k=3000): superfície plana per a LogReg i RF, "
                 "forta per a SVM-RBF", fontsize=12, y=1.06)
    nota(fig, "Mateixa escala de color als dos mapes. Train ≈ 0.999 a quasi tota la graella de LogReg i RF: amb d = 3000 "
              "dimensions i ≈ 680 pistes de train les classes ja són separables i la regularització no canvia la frontera. "
              "A l'SVM, C=1 amb gamma petita infraajusta (train 0.58–0.73).")
    fig.savefig(OUT / "07_sensibilitat_hiperparametres.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 08 · Matrius de confusió dels models finals (out-of-fold, 849 pistes)
# ---------------------------------------------------------------------------------------------
def matrius():
    sel = [("mfcc", "logreg", "Reg. logística"), ("mfcc", "svm", "SVM-RBF"), ("mel", "svm", "SVM-RBF")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    from matplotlib.colors import LinearSegmentedColormap
    for ax, (f, m, nom) in zip(axes, sel):
        cm = pd.read_csv(A / "classifiers" / f / f"matriu_{m}.csv", index_col=0)
        met = pd.read_csv(A / "classifiers" / f / "metriques.csv").set_index("model").loc[m]
        cfg = cfg_json(A / "classifiers" / f / "config.json")
        p = cm.values / cm.values.sum(1, keepdims=True)
        base = COL[f]
        cmap = LinearSegmentedColormap.from_list("c", ["#ffffff", base])
        ax.imshow(p, cmap=cmap, vmin=0, vmax=1)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                if cm.values[i, j] > 0:
                    ax.text(j, i, f"{cm.values[i, j]}", ha="center", va="center", fontsize=8,
                            color="white" if p[i, j] > 0.55 else "#191919")
        ax.set_xticks(range(10))
        ax.set_xticklabels(cm.columns, rotation=45, ha="right")
        ax.set_yticks(range(10))
        ax.set_yticklabels(cm.index)
        ax.set_xlabel("predit")
        ax.set_ylabel("real")
        ax.grid(False)
        ax.set_title(f"{NOM[f]} · {nom} ({met.params})\nfft={cfg['n_fft']}, ov={int(cfg['overlap']*100)}%, k={cfg['k']} · "
                     f"acc {met.val_acc:.3f} ± {met.val_acc_std:.3f}", fontsize=10)
    fig.suptitle("Matrius de confusió dels models finals (prediccions out-of-fold, 5 folds, 849 pistes; color = % de la fila)",
                 fontsize=12, y=1.06)
    nota(fig, "Errors recurrents: rock ↔ disco/country, hiphop ↔ reggae, country ↔ rock. Classical, metal i pop són els gèneres més fàcils.")
    fig.savefig(OUT / "08_matrius_confusio.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 09 · Bloc B: ARI vs nombre de grups
# ---------------------------------------------------------------------------------------------
def bloc_b():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    alg = {"kmeans": ("K-Means", "o", "-"), "ward": ("Ward", "s", "--"), "gmm": ("GMM (diag)", "^", "-."),
           "spectral": ("Espectral", "D", ":")}
    for ax, f in zip(axes, ["mfcc", "mel", "img"]):
        d = pd.read_csv(B / "sweep" / f / f"sweep_{f}.csv")
        cfg = cfg_json(B / "sweep" / f / "config.json")["boaw_cfg"]
        for a, (nom, m, ls) in alg.items():
            s = d.query("algorithm==@a").sort_values("n_clusters")
            ax.plot(s.n_clusters, s.ari, marker=m, ls=ls, ms=4, lw=1.4, color=COL[f],
                    alpha=1 if a == "kmeans" else 0.55, label=nom)
        b = d.sort_values("ari", ascending=False).iloc[0]
        ax.annotate(f"màx: {alg[b.algorithm][0]}, G={b.n_clusters}\nARI={b.ari:.3f}", (b.n_clusters, b.ari),
                    xytext=(0.5, 0.3), textcoords="axes fraction", fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", lw=0.8))
        ax.axvline(10, color="#191919", ls=":", lw=1)
        conf = f"k={cfg['k']}" if f == "img" else f"fft={cfg['n_fft']}, ov={int(cfg['overlap']*100)}%, k={cfg['k']}"
        ax.set_title(f"{NOM[f]} · {conf}")
        ax.set_xlabel("nombre de grups G")
        ax.legend(fontsize=8, loc="lower center", ncol=2)
    axes[0].set_ylim(0.07, 0.25)
    axes[0].set_ylabel("ARI (0 = atzar, 1 = gèneres perfectes)")
    fig.suptitle("Bloc B · Clustering (Hellinger + PCA 30D, 849 pistes): l'ARI és màxim a G ≈ 6–12 i després baixa",
                 fontsize=12, y=1.06)
    nota(fig, "Línia puntejada: G = 10 (nombre de gèneres). La puresa i l'NMI continuen pujant amb G (sobrefragmentació); l'ARI ho penalitza.")
    fig.savefig(OUT / "09_blocB_ari_vs_grups.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 10 · Bloc C: split per artista vs split aleatori (FMA, 3 gèneres)
# ---------------------------------------------------------------------------------------------
def bloc_c():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    models = [("random_forest", "RF"), ("svm", "SVM-RBF"), ("logreg", "Reg. log.")]
    xt, xl = [], []
    x = 0
    for f in ["mfcc", "mel"]:
        for m, nom in models:
            for k, (s, st) in enumerate([("random", dict(fmt="s", mfc="white")), ("artist", dict(fmt="o"))]):
                r = pd.read_csv(C / "classifiers" / s / f / "metriques.csv").set_index("model").loc[m]
                ax.errorbar(x + (k - 0.5) * 0.3, r.val_acc, yerr=r.val_acc_std, color=COL[f], ms=8, capsize=3, **st,
                            label=(f"split aleatori" if s == "random" else "split per artista") if (x == 0) else None)
            xt.append(x); xl.append(f"{nom}\n{'MFCC' if f == 'mfcc' else 'Log-Mel'}")
            x += 1
        x += 0.5
    ax.axhline(1 / 3, color=GRIS, ls=":", lw=1)
    ax.text(0, 1 / 3 + 0.01, "atzar (3 gèneres)", fontsize=8, color=TXT2)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=8.5)
    ax.set_ylim(0.25, 0.85)
    ax.set_ylabel("Accuracy CV (mitjana ± std 5 folds)")
    ax.set_title("Calibració: millor ajust de cada classificador (CV 5 folds, 255 pistes)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax = axes[1]
    res = pd.read_csv(C / "comparacio" / "millors_resultats.csv")
    cfg = pd.read_csv(C / "comparacio" / "millors_configuracions.csv").set_index("strategy")
    subs = ["train", "val", "test"]
    for k, s in enumerate(["random", "artist"]):
        v = res.query("strategy==@s").set_index("subset").loc[subs, "accuracy"].values
        c = cfg.loc[s]
        lab = (f"{'aleatori' if s == 'random' else 'per artista'}: {'MFCC' if c.feature == 'mfcc' else 'Log-Mel'} "
               f"fft={c.n_fft}, ov={int(c.overlap*100)}%, k={c.k}, RF")
        ax.bar(np.arange(3) + (k - 0.5) * 0.38, v, 0.36, color="#9c9c9c" if s == "random" else "#191919", label=lab)
        for i, vv in enumerate(v):
            e = se(vv, 45) if subs[i] != "train" else 0
            ax.text(i + (k - 0.5) * 0.38, vv + (se(vv, 45) if subs[i] != "train" else 0) + 0.015, f"{vv:.2f}", ha="center", fontsize=8.5)
            if e:
                ax.errorbar(i + (k - 0.5) * 0.38, vv, yerr=e, color="#666666", capsize=2, lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["train (210)", "validation (45)", "test (45)"])
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("Accuracy")
    ax.set_title("Millor combinació de cada partició avaluada al test")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.suptitle("Bloc C · FMA (300 pistes, hiphop/pop/rock): la fuga per artista infla l'accuracy de test (0.71 vs 0.51)",
                 fontsize=12, y=1.06)
    nota(fig, "Amb el split aleatori, el 29% de les pistes de test tenen un artista vist a train; amb el split per artista, 0%. "
              "Barres d'error al panell dret: error estàndard binomial amb 45 pistes (±7 pts).")
    fig.savefig(OUT / "10_blocC_artista_vs_aleatori.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in [k_continu, nfft_continu, solapament, cost, mfcc_vs_mel, default_vs_ajustat, sensibilitat, matrius,
               bloc_b, bloc_c]:
        fn()
        print("ok", fn.__name__)
