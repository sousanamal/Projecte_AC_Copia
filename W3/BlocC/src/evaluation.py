"""Mètriques estadístiques i d'avaluació (Top-k, test aparellat per folds)."""
import numpy as np


def top_k_accuracy(proba, y, k):
    """Fracció de pistes on el gènere correcte és entre les k opcions amb més probabilitat."""
    top = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


def paired_fold_diff(a, b):
    """Diferència aparellada (mateixos folds) entre dues sèries d'accuracy per fold."""
    d = np.asarray(a) - np.asarray(b)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(
        mean=float(d.mean()),
        se=float(se),
        wins=int((d > 0).sum()),
        n=len(d),
        verdict="supera el soroll" if len(d) > 1 and abs(d.mean()) > 2 * se else "dins del soroll",
    )
