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


def make_cv_grids(d, quick=False, seed=SEED):
    """Graelles per a la VALIDACIÓ CREUADA SIMPLE per hiperparàmetre (sense K-fold imbricat). Mateixes que al Bloc A.
    Per a cada model: com es construeix a partir d'un diccionari de paràmetres, la graella i el valor per defecte.
    d = dimensió de l'histograma (= k). Per què aquests valors: README del Bloc C i D10 del README principal.
      logreg        C ∈ {0.001, 0.01, 0.1, 1, 10, 100}: força de la regularització L2, escala log, inclou el default (1)
      random_forest max_features ∈ {sqrt, 0.1, 0.3} × min_samples_leaf ∈ {1, 3, 5}, 300 arbres (max_depth fora: redundant)
      svm           C ∈ {1, 10, 100} × gamma = f/d, f ∈ {0.03, 0.1, 0.3, 1} (f=1 ≈ 'scale', el default)"""
    C_lr = [0.01, 0.1, 1, 10] if quick else [0.001, 0.01, 0.1, 1, 10, 100]
    mf = ["sqrt", 0.3] if quick else ["sqrt", 0.1, 0.3]
    leaf = [1, 5] if quick else [1, 3, 5]
    C_svm = [1, 10] if quick else [1, 10, 100]
    gf = [0.1, 1] if quick else [0.03, 0.1, 0.3, 1]
    return {
        "random_forest": dict(grid=[{"max_features": a, "min_samples_leaf": b} for a in mf for b in leaf],
                              default={"max_features": "sqrt", "min_samples_leaf": 1}, x="min_samples_leaf", line="max_features"),
        "logreg": dict(grid=[{"C": c} for c in C_lr], default={"C": 1}, x="C"),
        "svm": dict(grid=[{"C": c, "gamma_f": f} for c in C_svm for f in gf], default={"C": 10, "gamma_f": 1}, x="gamma_f", line="C"),
    }


def make_from_params(name, params, d, seed=SEED):
    """Classificador amb uns hiperparàmetres concrets (els de la graella o els millors de la CV)."""
    if name == "random_forest":
        return RandomForestClassifier(300, max_features=params["max_features"], min_samples_leaf=int(params["min_samples_leaf"]),
                                      random_state=seed, n_jobs=-1)
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=float(params["C"]), max_iter=5000, random_state=seed))
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(C=float(params["C"]), gamma=float(params["gamma_f"]) / d, random_state=seed))
    raise ValueError(f"Classificador desconegut: {name}")
