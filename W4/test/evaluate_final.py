"""Avaluació d'una sola vegada per cada bundle final, a GTZAN-test i FMA."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

import settings as S

BLOC_A = S.REPO_ROOT / "W3" / "BlocA"
if str(BLOC_A) not in sys.path:
    sys.path.insert(0, str(BLOC_A))

from src.boaw import histograms
from src.cleaning import get_valid_files
from src.data import make_split
from src.features import _audio_one, default_n_mels, hop_from_overlap


MODEL_PATH = S.TEST_DIR.parent / "Classificador final" / "model_final_mfcc_fft1024_hop768_k1000.joblib"
CV_DIR = MODEL_PATH.parent / "results"
FMA_ROOT = S.REPO_ROOT / "data" / "fma_subset"
FMA_SAMPLE = S.REPO_ROOT / "W3" / "BlocC" / "results" / "comparacio" / "sample_300.csv"
OUTPUT_MARKER = S.METRICS / "model_final_execucio.json"
OUTPUT_PREFIX = "model_final"


def archive_previous_outputs(previous_sha):
    suffix = previous_sha[:10]
    for directory in (S.RESULTS, S.METRICS, S.PREDICTIONS, S.FIGURES):
        for path in directory.glob(f"{OUTPUT_PREFIX}_*"):
            if not path.is_file():
                continue
            archived = path.with_name(f"{path.stem}_sha_{suffix}{path.suffix}")
            if archived.exists():
                raise FileExistsError(f"No se sobreescriurà l'arxiu històric {archived}")
            path.replace(archived)


def extract_features(files, root, config):
    """Extrau MFCC directament per a les pistes demanades, sense crear memòria cau externa."""
    hop = hop_from_overlap(config["n_fft"], config["overlap"])
    n_mels = default_n_mels("mfcc", config["n_fft"])
    paths = [root / relative for relative in files]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Falten {len(missing)} fitxers d'àudio; primer: {missing[0]}")
    return Parallel(n_jobs=-1, prefer="threads")(
        delayed(_audio_one)(path, "mfcc", 20, n_mels, config["n_fft"], hop)
        for path in paths
    )


def score_set(y_true, prediction, probabilities, label_ids):
    accuracy = float(accuracy_score(y_true, prediction))
    macro_f1 = float(
        f1_score(y_true, prediction, labels=label_ids, average="macro", zero_division=0)
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        prediction,
        labels=label_ids,
        average=None,
        zero_division=0,
    )
    top = np.argsort(-probabilities, axis=1)
    top_k = {
        f"top{k}_accuracy": float(
            np.mean([y_true[i] in top[i, :k] for i in range(len(y_true))])
        )
        for k in (1, 2, 3)
    }
    return {
        "n_tracks": int(len(y_true)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_genre": pd.DataFrame(
            {
                "genere": [str(label) for label in label_ids],
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "suport": support,
            }
        ),
        **top_k,
    }


def plot_scenarios(cv, test, fma, fma_se):
    labels = ["CV OOF\nGTZAN", "Test\nGTZAN", "FMA\n(subset OOD)"]
    accuracy = [cv["accuracy_cv"], test["accuracy"], fma["accuracy"]]
    macro_f1 = [cv["macro_f1_cv"], test["macro_f1"], fma["macro_f1"]]
    accuracy_err = [
        cv["accuracy_std_folds"],
        test["accuracy_se_binomial"],
        fma_se,
    ]
    x = np.arange(3)
    width = 0.34
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.bar(
        x - width / 2,
        accuracy,
        width,
        yerr=accuracy_err,
        capsize=5,
        label="Accuracy (CV std / test SE binomial)",
        color="#4C72B0",
    )
    axis.bar(x + width / 2, macro_f1, width, label="Macro-F1", color="#55A868")
    for i, value in enumerate(accuracy):
        axis.text(x[i] - width / 2, value + accuracy_err[i] + 0.015, f"{value:.3f}",
                  ha="center", fontsize=8)
    for i, value in enumerate(macro_f1):
        axis.text(x[i] + width / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    axis.set(
        xticks=x,
        xticklabels=labels,
        ylabel="Puntuació",
        ylim=(0, 1.12),
        title="Rendiment: validació creuada, test GTZAN i comparació OOD amb FMA",
    )
    axis.text(
        0.5,
        -0.22,
        f"Test GTZAN: ±{test['accuracy_se_binomial']:.1%} error estàndard binomial · "
        f"FMA: {fma['n_tracks']} pistes etiquetades hiphop/pop/rock, només comparació externa",
        transform=axis.transAxes,
        ha="center",
        fontsize=8,
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(S.FIGURES / f"{OUTPUT_PREFIX}_01_comparacio_escenaris.png", dpi=160)
    plt.close(figure)


def plot_confusions(matrices, genres):
    figure, axes = plt.subplots(1, 3, figsize=(18, 6.4))
    for axis, (title, raw_matrix) in zip(axes, matrices.items()):
        row_sum = raw_matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            raw_matrix,
            row_sum,
            out=np.zeros_like(raw_matrix, dtype=float),
            where=row_sum > 0,
        )
        image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        axis.set(
            xticks=np.arange(len(genres)),
            xticklabels=genres,
            yticks=np.arange(len(genres)),
            yticklabels=genres,
            xlabel="Gènere predit",
            ylabel="Gènere real",
            title=title,
        )
        plt.setp(axis.get_xticklabels(), rotation=60, ha="right", rotation_mode="anchor")
        for row in range(len(genres)):
            for column in range(len(genres)):
                if normalized[row, column]:
                    axis.text(
                        column,
                        row,
                        f"{normalized[row, column]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if normalized[row, column] > 0.5 else "black",
                    )
    figure.colorbar(image, ax=axes, fraction=0.02, pad=0.02, label="Fracció per gènere real")
    figure.suptitle("Matrius de confusió normalitzades · validation OOF vs test i FMA")
    figure.savefig(S.FIGURES / f"{OUTPUT_PREFIX}_02_matrius_confusio.png", dpi=160)
    plt.close(figure)


def plot_test_diagnostics(y_true, prediction, probabilities, genres, test_metrics):
    table = test_metrics["per_genre"].set_index("genere").reindex(genres)
    figure, axis = plt.subplots(figsize=(9, 6))
    y = np.arange(len(genres))
    height = 0.24
    for offset, metric, color in (
        (-height, "precision", "#4C72B0"),
        (0, "recall", "#55A868"),
        (height, "f1", "#C44E52"),
    ):
        axis.barh(y + offset, table[metric], height, label=metric.capitalize(), color=color)
    axis.set(
        yticks=y,
        yticklabels=genres,
        xlabel="Puntuació",
        xlim=(0, 1),
        title="Precision, recall i F1 per gènere · test GTZAN",
    )
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(S.FIGURES / f"{OUTPUT_PREFIX}_03_metriques_per_genere.png", dpi=160)
    plt.close(figure)

    confidence = probabilities.max(axis=1)
    correct = prediction == y_true
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(
        [confidence[correct], confidence[~correct]],
        bins=np.linspace(0, 1, 11),
        label=[f"Encerts (n={correct.sum()})", f"Errors (n={(~correct).sum()})"],
        color=["#55A868", "#C44E52"],
        alpha=0.8,
    )
    axes[0].set(
        xlabel="Probabilitat màxima",
        ylabel="Nombre de pistes",
        title="Confiança segons si l'encert és correcte",
    )
    axes[0].legend(fontsize=8)
    top_scores = [
        test_metrics[f"top{k}_accuracy"]
        for k in (1, 2, 3)
    ]
    bars = axes[1].bar([1, 2, 3], top_scores, color="#4C72B0")
    axes[1].bar_label(bars, fmt="%.3f", padding=3)
    axes[1].set(
        xticks=[1, 2, 3],
        xlabel="Top-k",
        ylabel="Accuracy",
        ylim=(0, 1.08),
        title="Accuracy de les k classes més probables",
    )
    figure.tight_layout()
    figure.savefig(S.FIGURES / f"{OUTPUT_PREFIX}_04_confianca_topk.png", dpi=160)
    plt.close(figure)


def run():
    S.ensure_dirs()
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"No existeix l'artefacte final: {MODEL_PATH}")
    digest = hashlib.sha256()
    with MODEL_PATH.open("rb") as artifact_file:
        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
            digest.update(chunk)
    artifact_sha = digest.hexdigest()
    if OUTPUT_MARKER.exists():
        previous_run = json.loads(OUTPUT_MARKER.read_text(encoding="utf-8"))
        previous_sha = previous_run.get("artifact_sha256")
        if previous_sha == artifact_sha:
            raise FileExistsError(
                f"Aquest bundle ja s'ha avaluat ({OUTPUT_MARKER}); no es repetirà sobre el test."
            )
        if not previous_sha:
            raise RuntimeError(f"El marcador anterior no inclou l'empremta del model: {OUTPUT_MARKER}")
        archive_previous_outputs(previous_sha)
        print(f"Resultats de l'artefacte anterior arxivats amb el sufix sha_{previous_sha[:10]}.")

    bundle = joblib.load(MODEL_PATH)
    config = bundle["config"]
    expected = {"feature": "mfcc", "n_fft": 1024, "overlap": 0.25, "k": 1000, "model": "svm"}
    if any(config.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Configuració d'artefacte incorrecta: {config}")
    if config["training_partition"] != "train+validation":
        raise RuntimeError("L'artefacte no està ajustat sobre train+validation.")
    if not bundle["classifier"][-1].probability:
        raise RuntimeError("El classificador final no té predict_proba activat.")

    files, labels, genres = get_valid_files()
    split = make_split(files, labels)
    test_indices = np.asarray(split["test"])
    test_files = [files[index] for index in test_indices]
    if set(test_files) & set(bundle["trainval_files"]):
        raise RuntimeError("Hi ha pistes de test dins del conjunt d'entrenament del model final.")

    test_tracks = extract_features(test_files, S.REPO_ROOT / "data" / "genres_original", config)
    test_histograms = histograms(test_tracks, bundle["dictionary"])
    classifier = bundle["classifier"]
    test_prediction = classifier.predict(test_histograms)
    test_probabilities = classifier.predict_proba(test_histograms)
    test_metrics = score_set(
        labels[test_indices],
        test_prediction,
        test_probabilities,
        np.arange(len(genres)),
    )
    test_metrics["per_genre"]["genere"] = [
        genres[int(label)] for label in test_metrics["per_genre"]["genere"]
    ]
    test_metrics["accuracy_se_binomial"] = float(
        np.sqrt(test_metrics["accuracy"] * (1 - test_metrics["accuracy"]) / len(test_indices))
    )
    test_matrix = confusion_matrix(
        labels[test_indices], test_prediction, labels=np.arange(len(genres))
    )

    sample = pd.read_csv(FMA_SAMPLE)
    fma_genres = sorted(sample["genre"].astype(str).unique())
    if fma_genres != ["hiphop", "pop", "rock"]:
        raise RuntimeError(f"La mostra externa FMA no té els tres gèneres esperats: {fma_genres}")
    fma_files = sample["path"].astype(str).tolist()
    fma_labels_by_name = dict(zip(genres, range(len(genres))))
    fma_y = np.asarray([fma_labels_by_name[name] for name in sample["genre"]], dtype=int)
    fma_tracks = extract_features(fma_files, FMA_ROOT, config)
    fma_histograms = histograms(fma_tracks, bundle["dictionary"])
    fma_prediction = classifier.predict(fma_histograms)
    fma_probabilities = classifier.predict_proba(fma_histograms)
    fma_label_ids = np.asarray([fma_labels_by_name[name] for name in fma_genres])
    fma_metrics = score_set(fma_y, fma_prediction, fma_probabilities, fma_label_ids)
    fma_metrics["per_genre"]["genere"] = [
        genres[int(label)] for label in fma_metrics["per_genre"]["genere"]
    ]
    fma_metrics["domain_note"] = (
        "Mostra externa equilibrada (100 hiphop, 100 pop, 100 rock); comparativa OOD, no test GTZAN."
    )
    fma_se = float(
        np.sqrt(fma_metrics["accuracy"] * (1 - fma_metrics["accuracy"]) / len(fma_y))
    )
    fma_matrix = confusion_matrix(fma_y, fma_prediction, labels=np.arange(len(genres)))

    cv_summary = pd.read_csv(CV_DIR / "comparacio_classificadors.csv")
    cv_rows = cv_summary[cv_summary["model"] == "svm"]
    if len(cv_rows) != 1:
        raise RuntimeError("No es troba exactament una fila SVM a la comparació CV.")
    cv = cv_rows.iloc[0]
    cv_search = pd.read_csv(CV_DIR / "cerca_hiperparametres.csv")
    chosen_grid = cv_search[
        (cv_search["model"] == "svm")
        & np.isclose(cv_search["C"].astype(float), config["params"]["C"])
        & np.isclose(cv_search["gamma_f"].astype(float), config["params"]["gamma_f"])
    ]
    if len(chosen_grid) != 1:
        raise RuntimeError("No es troba la configuració SVM final a la graella de CV.")
    chosen_grid = chosen_grid.iloc[0]
    if not np.isclose(float(cv["accuracy_cv"]), float(chosen_grid["accuracy_cv"])) or not np.isclose(
        float(cv["macro_f1_cv"]), float(chosen_grid["macro_f1_cv"])
    ):
        raise RuntimeError("Els resultats CV resumits no corresponen a la configuració de l'artefacte.")

    validation_matrix_df = pd.read_csv(CV_DIR / "matriu_confusio.csv", index_col=0)
    if list(validation_matrix_df.index.astype(str)) != list(genres):
        raise RuntimeError("L'ordre de gèneres de la matriu CV no coincideix amb les dades GTZAN.")
    validation_matrix = validation_matrix_df.to_numpy(dtype=int)
    per_genre = test_metrics.pop("per_genre")
    fma_per_genre = fma_metrics.pop("per_genre")
    cv_metrics = {
        "accuracy": float(cv["accuracy_cv"]),
        "accuracy_std_folds": float(cv["accuracy_std_folds"]),
        "macro_f1": float(cv["macro_f1_cv"]),
        "params": config["params"],
        "n_tracks": int(len(split["train"]) + len(split["val"])),
    }

    comparisons = pd.DataFrame(
        [
            {
                "escenari": "CV OOF GTZAN",
                "n": cv_metrics["n_tracks"],
                "accuracy": cv_metrics["accuracy"],
                "macro_f1": cv_metrics["macro_f1"],
                "error_accuracy": cv_metrics["accuracy_std_folds"],
                "error_tipus": "std folds",
            },
            {
                "escenari": "Test GTZAN",
                "n": test_metrics["n_tracks"],
                "accuracy": test_metrics["accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "error_accuracy": test_metrics["accuracy_se_binomial"],
                "error_tipus": "SE binomial",
            },
            {
                "escenari": "FMA OOD (mostra 300)",
                "n": fma_metrics["n_tracks"],
                "accuracy": fma_metrics["accuracy"],
                "macro_f1": fma_metrics["macro_f1"],
                "error_accuracy": fma_se,
                "error_tipus": "SE binomial",
            },
        ]
    )
    comparisons.to_csv(S.METRICS / f"{OUTPUT_PREFIX}_comparacio.csv", index=False, float_format="%.4f")
    per_genre.to_csv(
        S.METRICS / f"{OUTPUT_PREFIX}_metriques_per_genere_gtzan.csv",
        index=False,
        float_format="%.4f",
    )
    pd.DataFrame(test_matrix, index=genres, columns=genres).to_csv(
        S.METRICS / f"{OUTPUT_PREFIX}_matriu_test_gtzan.csv", index_label="genere_real"
    )
    pd.DataFrame(fma_matrix, index=genres, columns=genres).to_csv(
        S.METRICS / f"{OUTPUT_PREFIX}_matriu_fma.csv", index_label="genere_real"
    )
    pd.DataFrame(
        {
            "fitxer": test_files,
            "real": [genres[index] for index in labels[test_indices]],
            "predit": [genres[index] for index in test_prediction],
            "confiança": test_probabilities.max(axis=1),
            "correcte": test_prediction == labels[test_indices],
        }
    ).to_csv(S.PREDICTIONS / f"{OUTPUT_PREFIX}_prediccions_test_gtzan.csv", index=False, float_format="%.5f")

    plot_scenarios(cv, test_metrics, fma_metrics, fma_se)
    plot_confusions(
        {
            "Validació CV OOF\nGTZAN": validation_matrix,
            "Test GTZAN": test_matrix,
            "FMA OOD\nmostra 300": fma_matrix,
        },
        genres,
    )
    plot_test_diagnostics(
        labels[test_indices],
        test_prediction,
        test_probabilities,
        genres,
        {**test_metrics, "per_genre": per_genre},
    )

    results = {
        "model": config,
        "artifact_sha256": artifact_sha,
        "cv": cv_metrics,
        "test_gtzan": test_metrics,
        "fma_ood": fma_metrics,
        "fma_accuracy_se_binomial": fma_se,
        "fma_genres": fma_genres,
        "fma_per_genre": fma_per_genre.to_dict(orient="records"),
        "fma_domain_note": fma_metrics["domain_note"],
        "run_at": datetime.now().isoformat(timespec="seconds"),
    }
    (S.METRICS / f"{OUTPUT_PREFIX}_metriques.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    confidence_correct = test_prediction == labels[test_indices]
    mean_confidence_correct = (
        float(test_probabilities.max(axis=1)[confidence_correct].mean())
        if confidence_correct.any()
        else None
    )
    mean_confidence_error = (
        float(test_probabilities.max(axis=1)[~confidence_correct].mean())
        if (~confidence_correct).any()
        else None
    )
    confusion_pairs = sorted(
        (
            (int(test_matrix[actual, predicted]), genres[actual], genres[predicted])
            for actual in range(len(genres))
            for predicted in range(len(genres))
            if actual != predicted and test_matrix[actual, predicted] > 0
        ),
        reverse=True,
    )[:5]
    report = [
        "# Avaluació del model final W4 · SVM-RBF",
        "",
        f"- Configuració: MFCC, n_fft=1024, solapament=25%, k=1000; "
        f"SVM C={config['params']['C']}, gamma={config['gamma']:.5g}.",
        "- L'artefacte entrenat sobre train+validation s'ha carregat; aquest script no ajusta cap transformació ni classificador.",
        "- Aquest bundle s'ha avaluat una vegada. FMA és una comparació externa OOD, no forma part del test GTZAN ni de la selecció.",
        "",
        "## Comparació",
        "",
        "| Escenari | n | Accuracy | Macro-F1 | Error estàndard accuracy |",
        "|---|---:|---:|---:|---:|",
        f"| CV OOF GTZAN | {int(cv_metrics['n_tracks'])} | {cv_metrics['accuracy']:.3f} | {cv_metrics['macro_f1']:.3f} | std folds {cv_metrics['accuracy_std_folds']:.3f} |",
        f"| Test GTZAN | {test_metrics['n_tracks']} | {test_metrics['accuracy']:.3f} | {test_metrics['macro_f1']:.3f} | ±{test_metrics['accuracy_se_binomial']:.3f} |",
        f"| FMA OOD (mostra 300) | {fma_metrics['n_tracks']} | {fma_metrics['accuracy']:.3f} | {fma_metrics['macro_f1']:.3f} | ±{fma_se:.3f} |",
        "",
        "FMA és una mostra equilibrada de 100 pistes per gènere (hiphop, pop, rock); no té les deu classes de GTZAN, així que el seu macro-F1 es calcula sobre aquestes tres classes reals. Les prediccions a les altres set classes de GTZAN compten com errors de recall.",
        "",
        "## Mètriques per gènere · test GTZAN",
        "",
        "| Gènere | Precision | Recall | F1 | Suport |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in per_genre.itertuples(index=False):
        report.append(
            f"| {row.genere} | {row.precision:.3f} | {row.recall:.3f} | {row.f1:.3f} | {row.suport} |"
        )
    report += [
        "",
        "## Confiança i errors · test GTZAN",
        "",
        f"- Confiança mitjana quan encerta: {mean_confidence_correct:.3f}."
        if mean_confidence_correct is not None
        else "- Confiança mitjana quan encerta: n/a.",
        f"- Confiança mitjana quan falla: {mean_confidence_error:.3f}."
        if mean_confidence_error is not None
        else "- Confiança mitjana quan falla: n/a.",
        f"- Top-1 / Top-2 / Top-3: {test_metrics['top1_accuracy']:.3f} / {test_metrics['top2_accuracy']:.3f} / {test_metrics['top3_accuracy']:.3f}.",
        "",
        "## Parelles de gèneres més confoses · test GTZAN",
        "",
        *(f"- {actual} → {predicted}: {count} pistes." for count, actual, predicted in confusion_pairs),
        "",
        "Figures: `figures/model_final_01_comparacio_escenaris.png`, `model_final_02_matrius_confusio.png`, `model_final_03_metriques_per_genere.png` i `model_final_04_confianca_topk.png`.",
    ]
    (S.RESULTS / f"{OUTPUT_PREFIX}_informe.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    OUTPUT_MARKER.write_text(
        json.dumps(
            {
                "artifact_sha256": artifact_sha,
                "gtzan_test_count": int(len(test_indices)),
                "fma_sample_count": int(len(fma_y)),
                "evaluated_at": results["run_at"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Test GTZAN: accuracy={test_metrics['accuracy']:.3f}, macro-F1={test_metrics['macro_f1']:.3f}")
    print(f"FMA (comparatiu OOD): accuracy={fma_metrics['accuracy']:.3f}, macro-F1={fma_metrics['macro_f1']:.3f}")
    print(f"Resultats: {S.RESULTS / f'{OUTPUT_PREFIX}_informe.md'}")


if __name__ == "__main__":
    run()
