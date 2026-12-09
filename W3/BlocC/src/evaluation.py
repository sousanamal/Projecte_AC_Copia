import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def top_k_accuracy(proba, y, k):
    """Fracció de pistes on el gènere correcte és entre les k opcions amb més probabilitat."""
    top = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


def plot_confusion(y_true, y_pred, genres, path, title=""):
    labels = list(range(len(genres)))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=genres).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format=".2f")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
