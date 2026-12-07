"""K-fold per a BoAW: el diccionari es torna a ajustar DINS de cada fold (només amb el train del fold)."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from .boaw import fit_dictionary, histograms
from .config import SEED
from .data import take


def fold_models(items, folds, k, fit=fit_dictionary, seed=SEED):
    return [fit(take(items, tr), k, seed + i) for i, (tr, va) in enumerate(folds)]


def fold_data(items, y, folds, models, hist=histograms):
    out = []
    for i, ((tr, va), m) in enumerate(zip(folds, models)):
        out.append(dict(fold=i, Htr=hist(take(items, tr), m), Hva=hist(take(items, va), m),
                        ytr=y[tr], yva=y[va]))
    return out


def fold_histograms(items, y, folds, k, fit=fit_dictionary, hist=histograms, seed=SEED):
    return fold_data(items, y, folds, fold_models(items, folds, k, fit, seed), hist)


def score_folds(fd, make_clf):
    """Entrena make_clf() a cada fold i retorna llista de dicts (fold, acc, f1, train_acc)."""
    rows = []
    for f in fd:
        clf = make_clf().fit(f["Htr"], f["ytr"])
        p = clf.predict(f["Hva"])
        rows.append(dict(fold=f["fold"], acc=accuracy_score(f["yva"], p),
                         f1=f1_score(f["yva"], p, average="macro"),
                         train_acc=accuracy_score(f["ytr"], clf.predict(f["Htr"]))))
    return rows
