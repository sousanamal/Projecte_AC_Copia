"""Genera un resum gràfic a partir de les mètriques ja desades del recomanador."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import recomanador as R


def generate_figure():
    results = R.paths(R.current_config())["results"]
    config_path = results / "config_final.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"No s'ha trobat la configuració ajustada: {config_path}")

    config = json.loads(config_path.read_text(encoding="cp1252"))
    fingerprint = config.get("classifier_fp")
    if not fingerprint:
        raise ValueError(f"No hi ha classifier_fp a {config_path}")

    variants_path = results / f"test_variants_{fingerprint}.csv"
    genres_path = results / f"test_per_genere_{fingerprint}.csv"
    for path in (variants_path, genres_path):
        if not path.is_file():
            raise FileNotFoundError(f"Falten resultats d'avaluació: {path}")

    variants = pd.read_csv(variants_path)
    genres = pd.read_csv(genres_path)
    baseline = variants[variants["variant"].str.startswith("0_")]
    system = variants[variants["variant"].str.startswith("4_")]
    alpha_rows = variants[variants["variant"].str.startswith("5_alpha=")].copy()
    if len(baseline) != 1 or len(system) != 1 or alpha_rows.empty:
        raise ValueError("Els CSV no contenen la baseline, el sistema i les variants alpha esperades.")

    alpha_rows["alpha"] = alpha_rows["variant"].str.extract(r"alpha=([0-9.]+)").astype(float)
    alpha_rows = alpha_rows.sort_values("alpha")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.3), constrained_layout=True)
    fig.suptitle("Com s'han comportat les recomanacions? · test GTZAN", fontsize=15, fontweight="bold")

    ax = axes[0]
    labels = ["KNN baseline\n(sense classificador)", "Sistema\n(classificador + similitud)"]
    x = range(2)
    width = 0.34
    for offset, metric, error, label, color in (
        (-width / 2, "precision", "precision_se", "Precisió@5", "#2878B5"),
        (width / 2, "ndcg", "ndcg_se", "NDCG@5", "#E07A2D"),
    ):
        values = [float(baseline.iloc[0][metric]), float(system.iloc[0][metric])]
        errors = [float(baseline.iloc[0][error]), float(system.iloc[0][error])]
        bars = ax.bar([i + offset for i in x], values, width, yerr=errors, capsize=3,
                      label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Puntuació (més alt = millor)")
    ax.set_title("Sistema vs. baseline")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1]
    genres = genres.sort_values("precision")
    bars = ax.barh(genres["genere"], genres["precision"], color="#2878B5")
    ax.axvline(float(system.iloc[0]["precision"]), color="#E07A2D", linestyle="--",
               label="Mitjana del sistema")
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Precisió@5")
    ax.set_title("Precisió per gènere de la consulta")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", alpha=0.2)

    ax = axes[2]
    line = ax.errorbar(alpha_rows["alpha"], alpha_rows["ndcg"], yerr=alpha_rows["ndcg_se"],
                       marker="o", capsize=3, color="#2878B5", label="NDCG@5")
    ax.set_xlabel("Alpha (pes de similitud acústica)")
    ax.set_ylabel("NDCG@5", color="#2878B5")
    ax.tick_params(axis="y", labelcolor="#2878B5")
    ax.set_ylim(0.55, 0.82)
    ax.set_xticks(alpha_rows["alpha"])
    ax2 = ax.twinx()
    diversity = ax2.plot(alpha_rows["alpha"], alpha_rows["diversitat_generes"],
                         marker="s", linestyle="--", color="#E07A2D", label="Diversitat de gèneres")[0]
    ax2.set_ylabel("Diversitat de gèneres", color="#E07A2D")
    ax2.tick_params(axis="y", labelcolor="#E07A2D")
    ax2.set_ylim(0, 0.45)
    ax.set_title("Trade-off: rellevància i diversitat")
    ax.legend([line, diversity], ["NDCG@5", "Diversitat de gèneres"],
              loc="lower left", frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    fig.text(
        0.5, -0.02,
        f"{int(system.iloc[0]['n_consultes'])} consultes de test · "
        "les barres d'error mostren l'error estàndard · "
        "Alpha=0 prioritza la probabilitat de gènere; alpha=1 prioritza la similitud.",
        ha="center", fontsize=9,
    )
    output = results / f"visualitzacio_resultats_test_{fingerprint}.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


if __name__ == "__main__":
    print(generate_figure())
