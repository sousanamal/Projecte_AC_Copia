"""Avaluació K-fold per al BoAW (reajustant el diccionari dins de cada fold)."""
from sklearn.metrics import accuracy_score, f1_score
from .boaw import fit_dictionary, histograms
from .config import SEED
from .data import take


def fold_histograms(tracks, y, folds, k, seed=SEED):
    """Per a cada fold: ajusta el diccionari amb el train i retorna histogrames de train i val."""
    out = []
    for i, (tr, va) in enumerate(folds):
        model = fit_dictionary(take(tracks, tr), k, seed + i)
        out.append(dict(
            fold=i,
            Htr=histograms(take(tracks, tr), model),
            Hva=histograms(take(tracks, va), model),
            ytr=y[tr],
            yva=y[va],
        ))
    return out


def score_folds(fd, make_clf):
    """Entrena make_clf() a cada fold i retorna mètriques per fold."""
    rows = []
    for f in fd:
        clf = make_clf().fit(f["Htr"], f["ytr"])
        p = clf.predict(f["Hva"])
        rows.append(dict(
            fold=f["fold"],
            val_acc=accuracy_score(f["yva"], p),
            val_f1=f1_score(f["yva"], p, average="macro"),
            train_acc=accuracy_score(f["ytr"], clf.predict(f["Htr"])),
        ))
    return rows
