"""Fàbrica unificada de classificadors i graelles d'hiperparàmetres per al Bloc C."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import SEED

CLASSIFIERS = ("random_forest", "logreg", "svm")
MODEL_NAMES = {
    "random_forest": "Random Forest",
    "logreg": "Regressió logística",
    "svm": "SVM-RBF",
}


def make_classifier(name, seed=SEED):
    """Retorna un classificador amb hiperparàmetres per defecte."""
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed))
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", random_state=seed))
    raise ValueError(f"Classificador desconegut: {name}")


def make_model_grids(d, quick=False, seed=SEED):
    """Retorna els models base i les graelles per a GridSearchCV (d = k)."""
    f = [0.3, 1, 3] if quick else [0.1, 0.3, 1, 3, 10]
    return {
        "random_forest": dict(
            default=lambda: make_classifier("random_forest", seed=seed),
            base=lambda: RandomForestClassifier(300, random_state=seed, n_jobs=1),
            grid={
                "max_features": ["sqrt", 0.1] if quick else ["sqrt", 0.1, 0.3],
                "min_samples_leaf": [1, 3],
                "max_depth": [None, 20],
            },
        ),
        "logreg": dict(
            default=lambda: make_classifier("logreg", seed=seed),
            base=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=seed)),
            grid={"logisticregression__C": [0.01, 0.1, 1] if quick else [0.001, 0.01, 0.1, 1, 10]},
        ),
        "svm": dict(
            default=lambda: make_classifier("svm", seed=seed),
            base=lambda: make_pipeline(StandardScaler(), SVC(probability=False, random_state=seed)),
            grid={
                "svc__C": [10, 100] if quick else [1, 10, 100, 1000],
                "svc__gamma": [x / d for x in f],
            },
        ),
    }
