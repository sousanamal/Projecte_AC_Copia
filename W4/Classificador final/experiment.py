"""Compara tres classificadors, genera gràfics i desa el model final sense tocar el test."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
W3_A = HERE.parents[1] / "W3" / "BlocA"
if str(W3_A) not in sys.path:
    sys.path.insert(0, str(W3_A))

from src.config import SEED
from src.boaw import fit_dictionary, histograms
from src.cv import fold_histograms
from src.data import get_data_cfg, make_split, take
from src.features import hop_from_overlap
from src.cleaning import get_valid_files


CONFIG = {"feature": "mfcc", "n_fft": 1024, "overlap": 0.25, "k": 1000}

# Decisió de projecte: el model final és SVM-RBF; els seus hiperparàmetres es trien
# de la graella CV existent. La comparació entre famílies es reporta sense amagar que
# la regressió logística té una accuracy mitjana lleugerament superior.
FINAL_MODEL = "svm"
FINAL_MODEL_PATH = HERE / "model_final_mfcc_fft1024_hop768_k1000.joblib"

MODEL_NAMES = {
    "svm": "SVM-RBF",
    "random_forest": "Random Forest",
    "logreg": "Regressió logística",
}


def parameter_grids():
    return {
        "svm": [
            {"C": c, "gamma_f": f}
            for c, f in itertools.product([1, 10, 100], [0.03, 0.1, 0.3, 1])
        ],
        "random_forest": [
            {"max_features": features, "min_samples_leaf": leaf}
            for features, leaf in itertools.product(["sqrt", 0.1, 0.3], [1, 3, 5])
        ],
        "logreg": [{"C": c} for c in [0.001, 0.01, 0.1, 1, 10, 100]],
    }


def make_model(name, params, dimension, probabilities=False):
    if name == "svm":
        pipeline = make_pipeline(
            StandardScaler(),
            SVC(
                C=float(params["C"]),
                gamma=float(params["gamma_f"]) / dimension,
                random_state=SEED,
            ),
        )
        if probabilities:
            return CalibratedClassifierCV(
                estimator=pipeline, method="sigmoid", cv=5, ensemble=False
            )
        return pipeline
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_features=params["max_features"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=SEED,
            n_jobs=-1,
        )
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(params["C"]), max_iter=5000, random_state=SEED),
    )


def parameter_label(params):
    return ", ".join(f"{key}={value}" for key, value in params.items())


def expected_calibration_error(confidence, correct, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        in_bin = (confidence >= edges[index]) & (
            confidence < edges[index + 1]
            if index < bins - 1
            else confidence <= edges[index + 1]
        )
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def write_confusion_plot(y_true, y_pred, genres, path):
    matrix = confusion_matrix(
        y_true, y_pred, labels=np.arange(len(genres)), normalize="true"
    )
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(len(genres)),
        yticks=np.arange(len(genres)),
        xticklabels=genres,
        yticklabels=genres,
        xlabel="Gènere predit",
        ylabel="Gènere real",
        title="Matriu de confusió normalitzada per fila (OOF)",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row, column in itertools.product(range(len(genres)), repeat=2):
        axis.text(
            column,
            row,
            f"{matrix[row, column]:.2f}",
            ha="center",
            va="center",
            color="white" if matrix[row, column] > threshold else "black",
            fontsize=7,
        )
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_reliability_plot(confidence, correct, path):
    edges = np.linspace(0.0, 1.0, 11)
    mean_confidence, accuracy = [], []
    for index in range(10):
        in_bin = (confidence >= edges[index]) & (
            confidence < edges[index + 1] if index < 9 else confidence <= 1
        )
        if in_bin.any():
            mean_confidence.append(confidence[in_bin].mean())
            accuracy.append(correct[in_bin].mean())
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], "k--", label="Calibratge perfecte")
    axis.plot(mean_confidence, accuracy, "o-", label="Model")
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Confiança mitjana",
        ylabel="Accuracy observada",
        title="Fiabilitat de les probabilitats (OOF)",
    )
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def generate_validation_plots(search, summary):
    """Genera les figures de validació a partir dels CSV de CV ja calculats."""
    svm = search[search["model"] == "svm"]
    gamma_values = sorted(svm["gamma_f"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, gamma_f in zip(axes.flat, gamma_values):
        rows = svm[svm["gamma_f"] == gamma_f].sort_values("C")
        ax.errorbar(
            rows["C"],
            rows["accuracy_cv"],
            yerr=rows["accuracy_std_folds"],
            marker="o",
            capsize=4,
            label="Accuracy ± std dels folds",
        )
        ax.plot(rows["C"], rows["macro_f1_cv"], marker="s", label="Macro-F1")
        ax.set_xscale("log")
        ax.set_xticks(rows["C"])
        ax.set_xticklabels([f"{value:g}" for value in rows["C"]])
        ax.set(
            xlabel="C (escala logarítmica)",
            ylabel="Puntuació",
            title=f"gamma_f = {gamma_f:g} (gamma = gamma_f / k)",
        )
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("SVM-RBF · efecte de C i gamma_f (5 folds)")
    fig.tight_layout()
    fig.savefig(RESULTS / "ajustament_svm_rbf.png", dpi=160)
    plt.close(fig)

    logreg = search[search["model"] == "logreg"].sort_values("C")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(logreg["C"], logreg["accuracy_cv"], yerr=logreg["accuracy_std_folds"],
                marker="o", capsize=4, label="Accuracy ± std dels folds")
    ax.plot(logreg["C"], logreg["macro_f1_cv"], marker="s", label="Macro-F1")
    ax.set_xscale("log")
    ax.set(
        xlabel="C (escala logarítmica)",
        ylabel="Puntuació",
        title="Regressió logística · efecte de C",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "ajustament_logistica.png", dpi=160)
    plt.close(fig)

    forest = search[search["model"] == "random_forest"]
    features_order = ["sqrt", 0.1, 0.3]
    forest = forest.copy()
    forest["_feature_label"] = forest["max_features"].map(
        lambda value: "sqrt" if str(value) == "sqrt" else float(value)
    )
    leaf_values = sorted(forest["min_samples_leaf"].unique())
    fig, axes = plt.subplots(1, len(leaf_values), figsize=(15, 5), sharey=True)
    for ax, leaf in zip(axes, leaf_values):
        rows = forest[forest["min_samples_leaf"] == leaf].copy()
        rows["_feature_order"] = rows["_feature_label"].map(
            {value: index for index, value in enumerate(features_order)}
        )
        rows = rows.sort_values("_feature_order")
        x = np.arange(len(rows))
        ax.errorbar(
            x,
            rows["accuracy_cv"],
            yerr=rows["accuracy_std_folds"],
            marker="o",
            capsize=4,
            label="Accuracy ± std dels folds",
        )
        ax.plot(x, rows["macro_f1_cv"], marker="s", label="Macro-F1")
        ax.set(
            xticks=x,
            xticklabels=[str(value) for value in rows["_feature_label"]],
            xlabel="max_features",
            ylabel="Puntuació",
            title=f"min_samples_leaf = {leaf}",
        )
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Random Forest · efecte de max_features i min_samples_leaf (5 folds)")
    fig.tight_layout()
    fig.savefig(RESULTS / "ajustament_random_forest.png", dpi=160)
    plt.close(fig)

    order = summary["model"].tolist()
    labels = [
        f"{row.model_nom}\n{row.params}"
        for row in summary.itertuples(index=False)
    ]
    x = np.arange(len(order))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    accuracy = summary["accuracy_cv"].to_numpy()
    macro_f1 = summary["macro_f1_cv"].to_numpy()
    error = summary["accuracy_std_folds"].to_numpy()
    ax.bar(x - width / 2, accuracy, width, yerr=error, capsize=4,
           label="Accuracy ± std dels folds", color="#4C72B0")
    ax.bar(x + width / 2, macro_f1, width, label="Macro-F1", color="#55A868")
    ax.set(
        xticks=x,
        xticklabels=labels,
        ylabel="Puntuació",
        ylim=(0, 1),
        title="Millor configuració de cada família · validació creuada",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "comparativa_millors_classificadors.png", dpi=160)
    plt.close(fig)

    folds = [
        np.asarray([float(value) for value in str(text).split(";")])
        for text in summary["fold_accuracies"]
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    for index, (row, values) in enumerate(zip(summary.itertuples(index=False), folds)):
        ax.plot(np.arange(1, len(values) + 1), values, marker="o", alpha=0.65,
                label=f"{row.model_nom} · cada fold")
        ax.errorbar(
            [len(values) + 0.35 + index * 0.25],
            [values.mean()],
            yerr=[values.std(ddof=1)],
            fmt="D",
            capsize=5,
            label=f"{row.model_nom} · mitjana ± std",
        )
    ax.set(
        xticks=np.arange(1, len(folds[0]) + 1),
        xlabel="Fold de validació",
        ylabel="Accuracy",
        title="Sensibilitat i estabilitat entre folds",
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "estabilitat_folds.png", dpi=160)
    plt.close(fig)

    matrix_path = RESULTS / "matriu_confusio.csv"
    if not matrix_path.exists():
        raise FileNotFoundError(f"No existeix la matriu OOF necessària: {matrix_path}")
    matrix = pd.read_csv(matrix_path, index_col=0)
    values = matrix.to_numpy(dtype=float)
    row_sums = values.sum(axis=1, keepdims=True)
    normalized = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set(
        xticks=np.arange(len(matrix.columns)),
        xticklabels=matrix.columns,
        yticks=np.arange(len(matrix.index)),
        yticklabels=matrix.index,
        xlabel="Gènere predit",
        ylabel="Gènere real",
        title=f"Matriu de confusió OOF · {MODEL_NAMES[FINAL_MODEL]} (validació)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for row in range(len(matrix.index)):
        for column in range(len(matrix.columns)):
            ax.text(column, row, f"{normalized[row, column]:.2f}", ha="center", va="center",
                    color="white" if normalized[row, column] > 0.5 else "black", fontsize=7)
    fig.colorbar(image, ax=ax, label="Fracció per gènere real")
    fig.tight_layout()
    fig.savefig(RESULTS / "matriu_confusio_svm_validacio.png", dpi=160)
    plt.close(fig)


def build_final_artifact(search):
    """Ajusta el diccionari i SVM finals a train+validation; el test no s'usa."""
    rows = search[search["model"] == "svm"]
    if rows.empty:
        raise RuntimeError("No hi ha resultats SVM a la graella de CV.")
    best = rows.sort_values(
        ["accuracy_cv", "macro_f1_cv", "accuracy_std_folds"],
        ascending=[False, False, True],
    ).iloc[0]
    params = {"C": float(best["C"]), "gamma_f": float(best["gamma_f"])}
    tracks, labels, genres, _ = get_data_cfg(CONFIG["feature"], CONFIG)
    files, labels_from_files, _ = get_valid_files()
    if len(files) != len(tracks) or not np.array_equal(labels, labels_from_files):
        raise RuntimeError("Les pistes extretes i les etiquetes no estan alineades.")
    split = make_split(files, labels)
    trainval = np.concatenate((split["train"], split["val"]))
    dictionary = fit_dictionary(take(tracks, trainval), CONFIG["k"], SEED)
    histograms_trainval = histograms(take(tracks, trainval), dictionary)
    classifier = make_pipeline(
        StandardScaler(),
        SVC(
            C=params["C"],
            gamma=params["gamma_f"] / CONFIG["k"],
            probability=True,
            random_state=SEED,
        ),
    )
    classifier.fit(histograms_trainval, labels[trainval])
    scaler_frames, kmeans = dictionary
    bundle = {
        "scaler_frames": scaler_frames,
        "kmeans": kmeans,
        "dictionary": dictionary,
        "classifier": classifier,
        "genres": list(genres),
        "config": {
            **CONFIG,
            "model": "svm",
            "params": params,
            "gamma": params["gamma_f"] / CONFIG["k"],
            "seed": SEED,
            "training_partition": "train+validation",
            "n_training_tracks": int(len(trainval)),
            "probability": True,
        },
        "trainval_files": [files[index] for index in trainval],
    }
    joblib.dump(bundle, FINAL_MODEL_PATH, compress=3)
    print(f"Model final entrenat amb {len(trainval)} pistes; artefacte: {FINAL_MODEL_PATH}")
    return params


def complete_existing_results():
    """Completa gràfics i artefacte a partir dels resultats de CV ja calculats."""
    search_path = RESULTS / "cerca_hiperparametres.csv"
    summary_path = RESULTS / "comparacio_classificadors.csv"
    metrics_path = RESULTS / "metriques_millor.json"
    for path in (search_path, summary_path, metrics_path):
        if not path.exists():
            raise FileNotFoundError(f"Falta el resultat de CV {path}; executeu el mode de CV complet.")
    search = pd.read_csv(search_path)
    summary = pd.read_csv(summary_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if len(summary) != 3 or set(summary["model"]) != set(MODEL_NAMES):
        raise RuntimeError("La comparació existent no conté els tres classificadors.")
    if metrics.get("model") != FINAL_MODEL:
        raise RuntimeError(
            "Les mètriques OOF guardades no són del SVM final; executeu la validació completa abans."
        )
    generate_validation_plots(search, summary)
    return build_final_artifact(search)


def run(final_model=FINAL_MODEL):
    RESULTS.mkdir(parents=True, exist_ok=True)
    cfg = dict(CONFIG)
    tracks, labels, genres, folds = get_data_cfg(cfg.pop("feature"), cfg)
    dimension = int(cfg["k"])
    fold_data = fold_histograms(tracks, labels, folds, dimension, seed=SEED)
    grids = parameter_grids()

    grid_rows = []
    best_params = {}
    best_fold_scores = {}
    model_summary = []
    for name, grid in grids.items():
        candidates = []
        for params in grid:
            fold_accuracies, fold_f1, train_accuracies = [], [], []
            for fold in fold_data:
                classifier = make_model(name, params, dimension).fit(
                    fold["Htr"], fold["ytr"]
                )
                predictions = classifier.predict(fold["Hva"])
                fold_accuracies.append(accuracy_score(fold["yva"], predictions))
                fold_f1.append(
                    f1_score(fold["yva"], predictions, average="macro", zero_division=0)
                )
                train_accuracies.append(
                    accuracy_score(fold["ytr"], classifier.predict(fold["Htr"]))
                )
            result = {
                "model": name,
                "model_nom": MODEL_NAMES[name],
                "params": parameter_label(params),
                "accuracy_cv": float(np.mean(fold_accuracies)),
                "accuracy_std_folds": float(np.std(fold_accuracies, ddof=1)),
                "accuracy_min_fold": float(np.min(fold_accuracies)),
                "accuracy_max_fold": float(np.max(fold_accuracies)),
                "macro_f1_cv": float(np.mean(fold_f1)),
                "macro_f1_std_folds": float(np.std(fold_f1, ddof=1)),
                "train_accuracy_mean": float(np.mean(train_accuracies)),
                "train_val_gap": float(np.mean(train_accuracies) - np.mean(fold_accuracies)),
                "fold_accuracies": ";".join(f"{value:.4f}" for value in fold_accuracies),
            }
            grid_rows.append({**result, **params})
            candidates.append((result, params, np.asarray(fold_accuracies)))
        chosen, params, fold_scores = max(
            candidates,
            key=lambda item: (
                item[0]["accuracy_cv"],
                item[0]["macro_f1_cv"],
                -item[0]["accuracy_std_folds"],
            ),
        )
        best_params[name] = params
        best_fold_scores[name] = fold_scores
        model_summary.append({**chosen, "params": parameter_label(params)})

    # Exporta tots els resultats de cerca (necessari per a W4/test/analysis.py:load_cv_reference)
    search = pd.DataFrame(grid_rows).sort_values(
        ["model", "accuracy_cv", "macro_f1_cv"], ascending=[True, False, False]
    )
    search.to_csv(RESULTS / "cerca_hiperparametres.csv", index=False, float_format="%.4f")

    summary = pd.DataFrame(model_summary).sort_values(
        ["accuracy_cv", "macro_f1_cv", "accuracy_std_folds"],
        ascending=[False, False, True],
    )
    summary.to_csv(
        RESULTS / "comparacio_classificadors.csv", index=False, float_format="%.4f"
    )

    # Selecció del model final (explícita si final_model està definit; automàtica per CV si és None)
    if final_model is not None:
        if final_model not in best_params:
            raise ValueError(f"Model desconegut a final_model: {final_model}")
        best_name = str(final_model)
        best_other = [m for m in summary["model"] if m != best_name][0]
        top_two = [best_name, best_other]
        selection_criteria_text = (
            "- Criteri: dins de cada model, millor accuracy mitjana dels folds (desempats per "
            f"macro-F1 i estabilitat); el model final és {MODEL_NAMES[best_name]} (FINAL_MODEL)."
        )
        robustness_conclusion = (
            "Si la diferència és dins del soroll (menys de 2 errors estàndard), els dos models "
            f"són pràcticament empatats. {MODEL_NAMES[best_name]} és el model final per decisió "
            "del projecte (FINAL_MODEL), no per una superioritat concloent."
        )
    else:
        top_two = summary["model"].iloc[:2].tolist()
        best_name = str(top_two[0])
        selection_criteria_text = (
            "- Criteri de selecció: millor accuracy mitjana dels folds; desempats per macro-F1 i estabilitat."
        )
        robustness_conclusion = (
            "La diferència és dins del soroll (menys de 2 errors estàndard): els dos models "
            "són pràcticament empatats. El primer queda seleccionat pel valor lleugerament "
            "superior d'accuracy mitjana, no per una superioritat concloent."
        )

    paired_delta = best_fold_scores[top_two[0]] - best_fold_scores[top_two[1]]
    paired_se = float(np.std(paired_delta, ddof=1) / np.sqrt(len(paired_delta)))
    paired_mean = float(np.mean(paired_delta))
    paired_wins = int(np.sum(paired_delta > 0))

    # La tria i les mètriques es calculen només sobre train+validation, amb prediccions OOF.
    selected_params = best_params[best_name]
    oof_true, oof_pred, oof_proba, per_fold = [], [], [], []
    for fold in fold_data:
        classifier = make_model(
            best_name, selected_params, dimension, probabilities=True
        ).fit(fold["Htr"], fold["ytr"])
        predictions = classifier.predict(fold["Hva"])
        probabilities = classifier.predict_proba(fold["Hva"])
        oof_true.append(fold["yva"])
        oof_pred.append(predictions)
        oof_proba.append(probabilities)
        per_fold.append(
            {
                "accuracy": accuracy_score(fold["yva"], predictions),
                "macro_f1": f1_score(
                    fold["yva"], predictions, average="macro", zero_division=0
                ),
            }
        )

    y_true = np.concatenate(oof_true)
    y_pred = np.concatenate(oof_pred)
    probabilities = np.vstack(oof_proba)
    confidence = probabilities.max(axis=1)
    correct = y_pred == y_true
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(genres)))
    pd.DataFrame(matrix, index=genres, columns=genres).to_csv(
        RESULTS / "matriu_confusio.csv", index_label="genere_real"
    )
    write_confusion_plot(y_true, y_pred, genres, RESULTS / "matriu_confusio.png")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(len(genres)),
        average=None,
        zero_division=0,
    )
    pd.DataFrame(
        {
            "genere": genres,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "suport": support,
        }
    ).to_csv(RESULTS / "metriques_per_genere.csv", index=False, float_format="%.4f")

    pairs = []
    for actual, predicted in itertools.product(range(len(genres)), repeat=2):
        if actual != predicted and matrix[actual, predicted]:
            pairs.append(
                {
                    "genere_real": genres[actual],
                    "genere_confos": genres[predicted],
                    "casos": int(matrix[actual, predicted]),
                    "fraccio_dels_errors": float(
                        matrix[actual, predicted] / max(1, np.sum(matrix) - np.trace(matrix))
                    ),
                }
            )
    pairs.sort(key=lambda row: row["casos"], reverse=True)
    pd.DataFrame(pairs).to_csv(
        RESULTS / "generes_confosos.csv", index=False, float_format="%.4f"
    )

    one_hot = np.eye(len(genres))[y_true]
    top_order = np.argsort(-probabilities, axis=1)
    confidence_metrics = {
        "accuracy_oof": float(accuracy_score(y_true, y_pred)),
        "macro_f1_oof": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "top2_accuracy_probabilitats": float(
            np.mean([y_true[i] in top_order[i, :2] for i in range(len(y_true))])
        ),
        "top3_accuracy_probabilitats": float(
            np.mean([y_true[i] in top_order[i, :3] for i in range(len(y_true))])
        ),
        "confiança_mitjana": float(confidence.mean()),
        "confiança_encerts": float(confidence[correct].mean()) if correct.any() else None,
        "confiança_errors": float(confidence[~correct].mean()) if (~correct).any() else None,
        "ece_10_bins": expected_calibration_error(confidence, correct),
        "brier_multiclasse": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "accuracy_std_folds": float(
            np.std([row["accuracy"] for row in per_fold], ddof=1)
        ),
        "accuracy_min_fold": float(min(row["accuracy"] for row in per_fold)),
        "accuracy_max_fold": float(max(row["accuracy"] for row in per_fold)),
        "macro_f1_std_folds": float(
            np.std([row["macro_f1"] for row in per_fold], ddof=1)
        ),
        "accuracy_per_fold": [round(row["accuracy"], 4) for row in per_fold],
        "macro_f1_per_fold": [round(row["macro_f1"], 4) for row in per_fold],
        "n_oof": int(len(y_true)),
    }
    write_reliability_plot(
        confidence, correct, RESULTS / "fiabilitat_confiança.png"
    )

    report_lines = [
        "# Classificador final · MFCC",
        "",
        f"- Característiques: MFCC; n_fft={CONFIG['n_fft']}; solapament={CONFIG['overlap']:.0%}; "
        f"hop={hop_from_overlap(CONFIG['n_fft'], CONFIG['overlap'])}; k={CONFIG['k']}.",
        f"- Protocol: {len(fold_data)} folds estratificats sobre train+validation; "
        f"{len(y_true)} prediccions out-of-fold.",
        "- **El test fixat no s'ha avaluat.** La selecció de paràmetres i de model fa servir els mateixos folds; "
        "per tant, la millor mitjana és lleugerament optimista.",
        selection_criteria_text,
        "",
        "## Graelles provades",
        "",
        "- SVM-RBF: C = 1, 10, 100; gamma = f/k per f = 0.03, 0.1, 0.3, 1.",
        "- Random Forest: 300 arbres; max_features = sqrt, 0.1, 0.3; min_samples_leaf = 1, 3, 5.",
        "- Regressió logística: C = 0.001, 0.01, 0.1, 1, 10, 100.",
        "",
        "## Comparació",
        "",
        "| Classificador | Millors paràmetres | Accuracy ± std | mín–màx folds | Macro-F1 | Train−validation |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        report_lines.append(
            f"| {row.model_nom} | {row.params} | {row.accuracy_cv:.3f} ± "
            f"{row.accuracy_std_folds:.3f} | {row.accuracy_min_fold:.3f}–"
            f"{row.accuracy_max_fold:.3f} | {row.macro_f1_cv:.3f} | {row.train_val_gap:.3f} |"
        )
    report_lines += [
        "",
        "## Robustesa de la tria",
        "",
        f"Comparant els dos primers models en els mateixos folds, "
        f"Δ accuracy ({MODEL_NAMES[top_two[0]]} − {MODEL_NAMES[top_two[1]]}) = "
        f"{paired_mean:+.4f} ± {paired_se:.4f} error estàndard; "
        f"{MODEL_NAMES[top_two[0]]} guanya {paired_wins}/{len(paired_delta)} folds. "
        + robustness_conclusion,
    ]
    report_lines += [
        "",
        f"## Millor model: {MODEL_NAMES[best_name]}",
        "",
        f"- Paràmetres: {parameter_label(selected_params)}.",
        f"- Accuracy OOF: {confidence_metrics['accuracy_oof']:.3f}; "
        f"macro-F1 OOF: {confidence_metrics['macro_f1_oof']:.3f}.",
        f"- Top-2 / Top-3 segons probabilitats: "
        f"{confidence_metrics['top2_accuracy_probabilitats']:.3f} / "
        f"{confidence_metrics['top3_accuracy_probabilitats']:.3f}.",
        f"- Confiança mitjana màxima: {confidence_metrics['confiança_mitjana']:.3f}; "
        f"encerts {confidence_metrics['confiança_encerts']:.3f}; "
        f"errors {confidence_metrics['confiança_errors']:.3f}.",
        f"- Calibratge: ECE (10 intervals) = {confidence_metrics['ece_10_bins']:.3f}; "
        f"Brier multiclasse = {confidence_metrics['brier_multiclasse']:.3f}. "
        "ECE i Brier més baixos són millors.",
        f"- Robustesa entre folds: accuracy {confidence_metrics['accuracy_std_folds']:.3f} "
        f"(mín {confidence_metrics['accuracy_min_fold']:.3f}, "
        f"màx {confidence_metrics['accuracy_max_fold']:.3f}); "
        f"macro-F1 std {confidence_metrics['macro_f1_std_folds']:.3f}.",
        f"- Accuracy per fold: {', '.join(f'{value:.3f}' for value in confidence_metrics['accuracy_per_fold'])}.",
        "",
        "## Mètriques per gènere",
        "",
        "| Gènere | Precisió | Recall | F1 | Suport |",
        "|---|---:|---:|---:|---:|",
    ]
    per_genre = pd.read_csv(RESULTS / "metriques_per_genere.csv")
    for row in per_genre.itertuples(index=False):
        report_lines.append(
            f"| {row.genere} | {row.precision:.3f} | {row.recall:.3f} | "
            f"{row.f1:.3f} | {row.suport} |"
        )
    report_lines += [
        "",
        "## Confusions més freqüents (real → predit)",
        "",
        "| Gènere real | Confós amb | Casos | % dels errors |",
        "|---|---|---:|---:|",
    ]
    if pairs:
        for row in pairs[:10]:
            report_lines.append(
                f"| {row['genere_real']} | {row['genere_confos']} | {row['casos']} | "
                f"{row['fraccio_dels_errors']:.1%} |"
            )
    else:
        report_lines.append("| — | Cap error OOF | 0 | 0% |")
    report_lines += [
        "",
        "Matriu de confusió i gràfic de fiabilitat: `matriu_confusio.csv` / "
        "`matriu_confusio.png` i `fiabilitat_confiança.png`.",
    ]
    (RESULTS / "informe.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    (RESULTS / "metriques_millor.json").write_text(
        json.dumps(
            {
                "model": best_name,
                "model_nom": MODEL_NAMES[best_name],
                "params": selected_params,
                "configuracio": CONFIG,
                "protocol": "5-fold OOF sobre train+validation; test no avaluat",
                "metriques": confidence_metrics,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(summary[["model_nom", "params", "accuracy_cv", "macro_f1_cv"]].to_string(index=False))
    print(f"\nMillor model: {MODEL_NAMES[best_name]} ({parameter_label(selected_params)})")
    print(f"Accuracy OOF: {confidence_metrics['accuracy_oof']:.3f}")
    print(f"Resultats: {RESULTS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--complete-existing",
        action="store_true",
        help="reutilitza els resultats CV existents; genera gràfics i artefacte final",
    )
    arguments = parser.parse_args()
    if arguments.complete_existing:
        complete_existing_results()
    else:
        run()