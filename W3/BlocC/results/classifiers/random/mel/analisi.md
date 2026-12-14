# Classificadors · mel · split random

- Configuració BoAW: {'n_fft': 1024, 'overlap': 0.5, 'k': 500} (millor de l'escombrat (split random, sense K-fold)) · d=500 · 5 folds (estratificats, aleatoris), els mateixos per a tots els valors.
- Protocol: validació creuada simple per valor d'hiperparàmetre (no imbricada). La mitjana del valor triat és lleugerament optimista; la xifra honesta és la del test (`03_comparacio_splits.py`).

| Model | Millor valor | Accuracy ± std | mín–màx folds | Macro F1 | Train | Train−val | Default | Δ vs default | Indistingibles del millor |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | max_features=sqrt, min_samples_leaf=1 | 0.635 ± 0.018 | 0.608–0.647 | 0.629 | 1.000 | 0.365 | 0.635 (max_features=sqrt, min_samples_leaf=1) | +0.0 pts (dins del soroll) | 8/9 |
| Regressió logística | C=0.001 | 0.584 ± 0.038 | 0.529–0.627 | 0.572 | 0.891 | 0.307 | 0.565 (C=1) | +2.0 pts (dins del soroll) | 4/6 |
| SVM-RBF | C=10, gamma_f=0.03 | 0.580 ± 0.033 | 0.529–0.608 | 0.572 | 0.887 | 0.307 | 0.565 (C=10, gamma_f=1) | +1.6 pts (dins del soroll) | 9/12 |

## Comparació aparellada entre els millors (mateixos folds)

| A | B | Δ A−B (pts) | EE | A guanya | Veredicte |
|---|---|---|---|---|---|
| Random Forest | Regressió logística | +5.1 | 1.5 | 4/5 folds | supera el soroll |
| Random Forest | SVM-RBF | +5.5 | 1.1 | 5/5 folds | supera el soroll |
| Regressió logística | SVM-RBF | +0.4 | 0.4 | 1/5 folds | dins del soroll |

## Random Forest: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | max_features=sqrt, min_samples_leaf=1 (default) | 0.635 ± 0.018 | 0.608–0.647 | 1.000 | +0.0 (0.0) | millor |
| 2 | max_features=0.3, min_samples_leaf=5 | 0.624 ± 0.064 | 0.529–0.686 | 0.946 | -1.2 (2.5) | indistingible del millor |
| 3 | max_features=0.3, min_samples_leaf=1 | 0.620 ± 0.066 | 0.529–0.667 | 1.000 | -1.6 (2.6) | indistingible del millor |
| 4 | max_features=0.1, min_samples_leaf=5 | 0.608 ± 0.060 | 0.529–0.667 | 0.936 | -2.7 (2.4) | indistingible del millor |
| 5 | max_features=0.3, min_samples_leaf=3 | 0.608 ± 0.065 | 0.529–0.667 | 0.988 | -2.7 (2.7) | indistingible del millor |
| 6 | max_features=0.1, min_samples_leaf=3 | 0.604 ± 0.047 | 0.529–0.647 | 0.984 | -3.1 (1.7) | indistingible del millor |
| 7 | max_features=0.1, min_samples_leaf=1 | 0.600 ± 0.049 | 0.529–0.647 | 1.000 | -3.5 (1.9) | indistingible del millor |
| 8 | max_features=sqrt, min_samples_leaf=5 | 0.596 ± 0.060 | 0.529–0.667 | 0.925 | -3.9 (2.5) | indistingible del millor |
| 9 | max_features=sqrt, min_samples_leaf=3 | 0.592 ± 0.021 | 0.569–0.627 | 0.978 | -4.3 (0.7) | pitjor |

## Regressió logística: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=0.001 | 0.584 ± 0.038 | 0.529–0.627 | 0.891 | +0.0 (0.0) | millor |
| 2 | C=0.01 | 0.573 ± 0.053 | 0.529–0.647 | 0.981 | -1.2 (1.8) | indistingible del millor |
| 3 | C=0.1 | 0.573 ± 0.043 | 0.510–0.627 | 1.000 | -1.2 (1.8) | indistingible del millor |
| 4 | C=1 (default) | 0.565 ± 0.038 | 0.510–0.608 | 1.000 | -2.0 (1.6) | indistingible del millor |
| 5 | C=10 | 0.557 ± 0.038 | 0.510–0.608 | 1.000 | -2.7 (1.3) | pitjor |
| 6 | C=100 | 0.529 ± 0.039 | 0.490–0.569 | 1.000 | -5.5 (0.7) | pitjor |

## SVM-RBF: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=10, gamma_f=0.03 | 0.580 ± 0.033 | 0.529–0.608 | 0.887 | +0.0 (0.0) | millor |
| 2 | C=10, gamma_f=0.1 | 0.580 ± 0.045 | 0.510–0.627 | 0.969 | +0.0 (2.3) | indistingible del millor |
| 3 | C=10, gamma_f=0.3 | 0.569 ± 0.057 | 0.490–0.647 | 0.998 | -1.2 (2.3) | indistingible del millor |
| 4 | C=10, gamma_f=1 (default) | 0.565 ± 0.058 | 0.471–0.608 | 1.000 | -1.6 (2.9) | indistingible del millor |
| 5 | C=100, gamma_f=0.3 | 0.565 ± 0.058 | 0.490–0.647 | 1.000 | -1.6 (2.1) | indistingible del millor |
| 6 | C=100, gamma_f=1 | 0.565 ± 0.058 | 0.471–0.608 | 1.000 | -1.6 (2.9) | indistingible del millor |
| 7 | C=100, gamma_f=0.03 | 0.557 ± 0.051 | 0.490–0.608 | 0.998 | -2.4 (1.6) | indistingible del millor |
| 8 | C=100, gamma_f=0.1 | 0.553 ± 0.061 | 0.490–0.647 | 1.000 | -2.7 (2.4) | indistingible del millor |
| 9 | C=1, gamma_f=1 | 0.545 ± 0.035 | 0.510–0.588 | 0.971 | -3.5 (2.4) | indistingible del millor |
| 10 | C=1, gamma_f=0.3 | 0.541 ± 0.022 | 0.510–0.569 | 0.881 | -3.9 (1.1) | pitjor |
| 11 | C=1, gamma_f=0.03 | 0.537 ± 0.022 | 0.510–0.569 | 0.744 | -4.3 (1.6) | pitjor |
| 12 | C=1, gamma_f=0.1 | 0.537 ± 0.022 | 0.510–0.569 | 0.769 | -4.3 (1.4) | pitjor |
