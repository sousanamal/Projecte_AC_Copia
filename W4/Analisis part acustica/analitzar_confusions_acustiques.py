"""Relaciona errors del test final amb semblança acústica descriptiva del CSV GTZAN."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
FEATURES_PATH = REPO_ROOT / "W4" / "features_30_sec.csv"
PREDICTIONS_PATH = (
    REPO_ROOT / "W4" / "test" / "results" / "predictions"
    / "model_final_prediccions_test_gtzan.csv"
)

METADATA_COLUMNS = {"filename", "length", "label"}


def _basename(path):
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def _top_features(feature_values, labels, filenames, actual, predicted, excluded, columns):
    actual_mask = (labels == actual) & ~np.isin(filenames, list(excluded))
    predicted_mask = labels == predicted
    scores = []
    for column in columns:
        actual_values = feature_values.loc[actual_mask, column].to_numpy()
        predicted_values = feature_values.loc[predicted_mask, column].to_numpy()
        auc = mannwhitneyu(actual_values, predicted_values, alternative="two-sided").statistic
        scores.append((abs(float(auc) / (len(actual_values) * len(predicted_values)) - 0.5), column))
    return [column for _, column in sorted(scores, reverse=True)[:5]]


def _pair_distances(z, labels, filenames, actual, predicted, error_files):
    distances_to_actual, distances_to_predicted = [], []
    actual_rows = np.flatnonzero(labels == actual)
    predicted_centroid = np.median(z[labels == predicted], axis=0)
    for filename in error_files:
        actual_reference = actual_rows[filenames[actual_rows] != filename]
        if not len(actual_reference):
            raise RuntimeError(f"No hi ha pistes de referència per al gènere {actual}.")
        actual_centroid = np.median(z[actual_reference], axis=0)
        row = np.flatnonzero(filenames == filename)
        if len(row) != 1:
            raise RuntimeError(f"El fitxer {filename} no és únic al CSV acústic.")
        distances_to_actual.append(np.linalg.norm(z[row[0]] - actual_centroid))
        distances_to_predicted.append(np.linalg.norm(z[row[0]] - predicted_centroid))
    return np.asarray(distances_to_actual), np.asarray(distances_to_predicted)


def _plot_matrices(genres, confusion, cosine):
    row_sums = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(
        confusion,
        row_sums,
        out=np.zeros_like(confusion, dtype=float),
        where=row_sums > 0,
    )
    figure, axes = plt.subplots(1, 2, figsize=(16, 7))
    confusion_image = axes[0].imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    cosine_image = axes[1].imshow(cosine, cmap="coolwarm", vmin=-1, vmax=1)
    for axis, title in zip(
        axes,
        ("Test final: confusió normalitzada per gènere real",
         "Similitud cosinus entre perfils acústics mitjans"),
    ):
        axis.set(
            xticks=np.arange(len(genres)),
            xticklabels=genres,
            yticks=np.arange(len(genres)),
            yticklabels=genres,
            xlabel="Gènere predit / comparat",
            ylabel="Gènere real",
            title=title,
        )
        plt.setp(axis.get_xticklabels(), rotation=55, ha="right", rotation_mode="anchor")
    for i in range(len(genres)):
        for j in range(len(genres)):
            axes[0].text(
                j, i, f"{normalized[i, j]:.2f}\n(n={confusion[i, j]})",
                ha="center", va="center", fontsize=7,
                color="white" if normalized[i, j] > 0.55 else "black",
            )
            axes[1].text(
                j, i, f"{cosine[i, j]:.2f}",
                ha="center", va="center", fontsize=7,
                color="white" if abs(cosine[i, j]) > 0.55 else "black",
            )
    figure.colorbar(confusion_image, ax=axes[0], fraction=0.046, pad=0.04, label="Fracció de pistes")
    figure.colorbar(cosine_image, ax=axes[1], fraction=0.046, pad=0.04, label="Cosinus (-1 a 1)")
    figure.suptitle(
        "Errors del SVM-RBF en el test vs. semblança dels descriptors acústics GTZAN",
        y=1.02,
    )
    figure.tight_layout()
    path = HERE / "matriu_confusio_i_similitud_acustica.png"
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return path


def _plot_pair_profiles(pairs, features, z, labels, filenames, feature_columns):
    selected_pairs = pairs.head(3)
    figure, axes = plt.subplots(
        1, len(selected_pairs), figsize=(6.3 * len(selected_pairs), 5), squeeze=False
    )
    z_index = {column: index for index, column in enumerate(feature_columns)}
    for axis, row in zip(axes[0], selected_pairs.itertuples(index=False)):
        actual, predicted = row.real, row.predit
        error_files = row.error_files
        selected = _top_features(
            features, labels, filenames, actual, predicted, error_files, feature_columns
        )
        feature_indices = [z_index[column] for column in selected]
        actual_values = np.median(
            z[labels == actual][:, feature_indices], axis=0
        )
        predicted_values = np.median(
            z[labels == predicted][:, feature_indices], axis=0
        )
        error_rows = np.isin(filenames, error_files)
        error_values = np.median(z[error_rows][:, feature_indices], axis=0)
        x = np.arange(len(selected))
        axis.plot(x, actual_values, marker="o", label=f"Gènere real: {actual}")
        axis.plot(x, predicted_values, marker="o", label=f"Gènere predit: {predicted}")
        axis.plot(x, error_values, marker="D", linestyle="--", label="Errors del test (mediana)")
        axis.axhline(0, color="grey", linewidth=0.7, alpha=0.5)
        axis.set(
            xticks=x,
            xticklabels=selected,
            ylabel="Mediana estandarditzada (z-score)",
            title=f"{actual} → {predicted} · n={row.n_errors}; "
                  f"{row.fraction_errors_closer_to_pred:.0%} errors més a prop acústicament del predit",
        )
        plt.setp(axis.get_xticklabels(), rotation=55, ha="right")
        axis.grid(axis="y", alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle("Perfil de característiques dels errors en les confusions més freqüents")
    figure.tight_layout()
    path = HERE / "perfils_acustics_confusions_principals.png"
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return path


def main():
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(f"No es troba el CSV de característiques: {FEATURES_PATH}")
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"No es troben les prediccions del test final: {PREDICTIONS_PATH}"
        )

    features = pd.read_csv(FEATURES_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)
    required_features = METADATA_COLUMNS
    if not required_features.issubset(features.columns):
        raise RuntimeError(f"Falten columnes requerides al CSV acústic: {required_features - set(features.columns)}")
    required_predictions = {"fitxer", "real", "predit", "correcte"}
    if not required_predictions.issubset(predictions.columns):
        raise RuntimeError(
            f"Falten columnes a les prediccions finals: {required_predictions - set(predictions.columns)}"
        )
    if len(predictions) != 150:
        raise RuntimeError(f"S'esperaven les 150 pistes del test final; n'hi ha {len(predictions)}.")
    if features["filename"].duplicated().any():
        raise RuntimeError("El CSV acústic conté noms de pista duplicats.")

    feature_columns = [
        column for column in features.columns
        if column not in METADATA_COLUMNS and pd.api.types.is_numeric_dtype(features[column])
    ]
    if len(feature_columns) < 2:
        raise RuntimeError("No s'han trobat prou característiques acústiques numèriques.")
    features[feature_columns] = features[feature_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(features[feature_columns].to_numpy()).all():
        raise RuntimeError("El CSV acústic conté valors absents o no finits.")

    features = features.copy()
    features["_fitxer_base"] = features["filename"].map(_basename)
    predictions = predictions.copy()
    predictions["_fitxer_base"] = predictions["fitxer"].map(_basename)
    merged = predictions.merge(
        features,
        on="_fitxer_base",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    missing = merged["_merge"] != "both"
    if missing.any():
        raise RuntimeError(
            f"{int(missing.sum())} pistes del test no coincideixen amb el CSV acústic."
        )
    if (merged["real"] != merged["label"]).any():
        raise RuntimeError("Les etiquetes del CSV acústic no coincideixen amb el gènere real.")

    genres = sorted(features["label"].astype(str).unique())
    if set(merged["real"]) != set(genres):
        raise RuntimeError("El test final i el CSV no contenen el mateix conjunt de gèneres.")
    labels = features["label"].astype(str).to_numpy()
    filenames = features["_fitxer_base"].to_numpy()
    z = StandardScaler().fit_transform(features[feature_columns])
    centroids = np.vstack([np.median(z[labels == genre], axis=0) for genre in genres])
    acoustic_cosine = cosine_similarity(centroids)
    confusion = confusion_matrix(merged["real"], merged["predit"], labels=genres)

    pair_rows = []
    errors = merged[merged["real"] != merged["predit"]]
    for (actual, predicted), group in errors.groupby(["real", "predit"], sort=False):
        error_files = group["_fitxer_base"].astype(str).tolist()
        d_actual, d_predicted = _pair_distances(
            z, labels, filenames, actual, predicted, error_files
        )
        i, j = genres.index(actual), genres.index(predicted)
        support = int((merged["real"] == actual).sum())
        pair_rows.append(
            {
                "real": actual,
                "predit": predicted,
                "n_errors": len(group),
                "support_real_test": support,
                "fraction_of_real_class": len(group) / support,
                "cosine_centroids": float(acoustic_cosine[i, j]),
                "fraction_errors_closer_to_pred": float((d_predicted < d_actual).mean()),
                "median_distance_real_z": float(np.median(d_actual)),
                "median_distance_pred_z": float(np.median(d_predicted)),
                "error_files": error_files,
            }
        )
    pairs = pd.DataFrame(pair_rows).sort_values(
        ["n_errors", "cosine_centroids"], ascending=[False, False]
    ).reset_index(drop=True)
    if pairs.empty:
        raise RuntimeError("No hi ha errors al test final per analitzar.")
    pairs.drop(columns="error_files").to_csv(
        HERE / "similitud_i_confusions_per_genere.csv", index=False, float_format="%.4f"
    )

    matrix_plot = _plot_matrices(genres, confusion, acoustic_cosine)
    profile_plot = _plot_pair_profiles(
        pairs, features, z, labels, filenames, feature_columns
    )
    report_lines = [
        "# Anàlisi acústica de les confusions · W4",
        "",
        f"- Font d'errors: prediccions del test final, {len(merged)} pistes.",
        f"- Font acústica: `{FEATURES_PATH.relative_to(REPO_ROOT)}`, {len(features)} pistes GTZAN, "
        f"{len(feature_columns)} descriptors numèrics.",
        "- Les característiques s'han estandarditzat globalment abans de comparar els perfils; "
        "la similitud cosinus es calcula entre medianes per gènere.",
        "- `fraction_errors_closer_to_pred` és la fracció d'errors més a prop de la mediana "
        "estandarditzada del gènere predit que de la del gènere real.",
        "",
        "## Confusions observades i evidència acústica",
        "",
        "| Real → predit | Errors | % del gènere real al test | Cosinus entre perfils | Errors més a prop del predit |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in pairs.itertuples(index=False):
        report_lines.append(
            f"| {row.real} → {row.predit} | {row.n_errors} | {row.fraction_of_real_class:.1%} | "
            f"{row.cosine_centroids:.3f} | {row.fraction_errors_closer_to_pred:.1%} |"
        )
    report_lines.extend(
        [
            "",
            "## Figures",
            "",
            f"- `{matrix_plot.name}`: matriu de confusió del test al costat de la similitud cosinus entre perfils acústics.",
            f"- `{profile_plot.name}`: per a les tres confusions més freqüents, medianes estandarditzades dels descriptors més discriminatoris del parell i dels errors del test.",
            "",
            "## Interpretació i límits",
            "",
            "Una similitud cosinus alta entre dos perfils i errors més a prop del perfil predit són evidència descriptiva "
            "que aquests gèneres comparteixen valors en aquests descriptors. No demostra causalitat: el CSV conté "
            "resums acústics de pistes completes, mentre que el classificador final treballa amb histogrames BoAW "
            "de MFCC per frames. La matriu també és sorollosa perquè el test té 15 pistes per gènere.",
            "",
            "Les dades, el model i les prediccions originals no s'han modificat; aquesta anàlisi és només post-hoc.",
        ]
    )
    (HERE / "informe_analisi_acustica.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(f"Informe: {HERE / 'informe_analisi_acustica.md'}")
    print(f"Figures: {matrix_plot}, {profile_plot}")
    print(pairs.drop(columns="error_files").to_string(index=False))


if __name__ == "__main__":
    main()
