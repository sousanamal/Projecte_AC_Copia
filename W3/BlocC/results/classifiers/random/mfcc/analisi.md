# Classificadors · mfcc · split random

- Configuració BoAW: {'n_fft': 256, 'overlap': 0.25, 'k': 1000} (millor de l'escombrat (split random, sense K-fold)) · d=1000 · 5 folds (estratificats, aleatoris), els mateixos per a tots els valors.
- Protocol: validació creuada simple per valor d'hiperparàmetre (no imbricada). La mitjana del valor triat és lleugerament optimista; la xifra honesta és la del test (`03_comparacio_splits.py`).

| Model | Millor valor | Accuracy ± std | mín–màx folds | Macro F1 | Train | Train−val | Default | Δ vs default | Indistingibles del millor |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | max_features=0.3, min_samples_leaf=1 | 0.671 ± 0.064 | 0.608–0.765 | 0.665 | 1.000 | 0.329 | 0.627 (max_features=sqrt, min_samples_leaf=1) | +4.3 pts (dins del soroll) | 9/9 |
| Regressió logística | C=0.01 | 0.635 ± 0.056 | 0.588–0.725 | 0.631 | 0.996 | 0.361 | 0.616 (C=1) | +2.0 pts (dins del soroll) | 6/6 |
| SVM-RBF | C=10, gamma_f=0.1 | 0.624 ± 0.061 | 0.569–0.725 | 0.620 | 0.983 | 0.360 | 0.600 (C=10, gamma_f=1) | +2.4 pts (dins del soroll) | 10/12 |

## Comparació aparellada entre els millors (mateixos folds)

| A | B | Δ A−B (pts) | EE | A guanya | Veredicte |
|---|---|---|---|---|---|
| Random Forest | Regressió logística | +3.5 | 2.3 | 4/5 folds | dins del soroll |
| Random Forest | SVM-RBF | +4.7 | 1.0 | 5/5 folds | supera el soroll |
| Regressió logística | SVM-RBF | +1.2 | 1.5 | 3/5 folds | dins del soroll |

## Random Forest: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | max_features=0.3, min_samples_leaf=1 | 0.671 ± 0.064 | 0.608–0.765 | 1.000 | +0.0 (0.0) | millor |
| 2 | max_features=0.3, min_samples_leaf=5 | 0.663 ± 0.070 | 0.608–0.784 | 0.987 | -0.8 (1.5) | indistingible del millor |
| 3 | max_features=sqrt, min_samples_leaf=3 | 0.655 ± 0.045 | 0.588–0.706 | 0.995 | -1.6 (2.2) | indistingible del millor |
| 4 | max_features=0.1, min_samples_leaf=1 | 0.651 ± 0.068 | 0.569–0.745 | 1.000 | -2.0 (2.1) | indistingible del millor |
| 5 | max_features=0.1, min_samples_leaf=5 | 0.651 ± 0.085 | 0.588–0.784 | 0.981 | -2.0 (2.8) | indistingible del millor |
| 6 | max_features=0.1, min_samples_leaf=3 | 0.647 ± 0.054 | 0.569–0.706 | 0.997 | -2.4 (2.2) | indistingible del millor |
| 7 | max_features=0.3, min_samples_leaf=3 | 0.643 ± 0.051 | 0.588–0.725 | 0.998 | -2.7 (1.6) | indistingible del millor |
| 8 | max_features=sqrt, min_samples_leaf=5 | 0.639 ± 0.058 | 0.588–0.725 | 0.969 | -3.1 (2.5) | indistingible del millor |
| 9 | max_features=sqrt, min_samples_leaf=1 (default) | 0.627 ± 0.050 | 0.549–0.667 | 1.000 | -4.3 (2.7) | indistingible del millor |

## Regressió logística: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=0.01 | 0.635 ± 0.056 | 0.588–0.725 | 0.996 | +0.0 (0.0) | millor |
| 2 | C=0.001 | 0.631 ± 0.049 | 0.588–0.706 | 0.912 | -0.4 (3.0) | indistingible del millor |
| 3 | C=0.1 | 0.624 ± 0.064 | 0.529–0.706 | 1.000 | -1.2 (1.3) | indistingible del millor |
| 4 | C=1 (default) | 0.616 ± 0.043 | 0.549–0.667 | 1.000 | -2.0 (1.6) | indistingible del millor |
| 5 | C=10 | 0.608 ± 0.052 | 0.529–0.667 | 1.000 | -2.7 (1.8) | indistingible del millor |
| 6 | C=100 | 0.608 ± 0.054 | 0.529–0.667 | 1.000 | -2.7 (2.2) | indistingible del millor |

## SVM-RBF: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=10, gamma_f=0.1 | 0.624 ± 0.061 | 0.569–0.725 | 0.983 | +0.0 (0.0) | millor |
| 2 | C=1, gamma_f=0.03 | 0.620 ± 0.079 | 0.529–0.706 | 0.748 | -0.4 (2.7) | indistingible del millor |
| 3 | C=10, gamma_f=0.03 | 0.620 ± 0.049 | 0.549–0.667 | 0.874 | -0.4 (1.9) | indistingible del millor |
| 4 | C=100, gamma_f=0.03 | 0.616 ± 0.053 | 0.549–0.686 | 0.999 | -0.8 (2.9) | indistingible del millor |
| 5 | C=1, gamma_f=0.1 | 0.600 ± 0.070 | 0.510–0.667 | 0.762 | -2.4 (2.2) | indistingible del millor |
| 6 | C=10, gamma_f=1 (default) | 0.600 ± 0.074 | 0.510–0.686 | 1.000 | -2.4 (3.1) | indistingible del millor |
| 7 | C=100, gamma_f=1 | 0.600 ± 0.074 | 0.510–0.686 | 1.000 | -2.4 (3.1) | indistingible del millor |
| 8 | C=10, gamma_f=0.3 | 0.588 ± 0.097 | 0.471–0.706 | 0.999 | -3.5 (3.2) | indistingible del millor |
| 9 | C=1, gamma_f=1 | 0.584 ± 0.054 | 0.529–0.667 | 0.976 | -3.9 (1.6) | pitjor |
| 10 | C=1, gamma_f=0.3 | 0.580 ± 0.053 | 0.529–0.667 | 0.863 | -4.3 (0.7) | pitjor |
| 11 | C=100, gamma_f=0.1 | 0.576 ± 0.051 | 0.510–0.627 | 1.000 | -4.7 (2.4) | indistingible del millor |
| 12 | C=100, gamma_f=0.3 | 0.576 ± 0.086 | 0.451–0.667 | 1.000 | -4.7 (3.4) | indistingible del millor |
