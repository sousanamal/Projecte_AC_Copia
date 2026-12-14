# Classificadors · mel · split artist

- Configuració BoAW: {'n_fft': 128, 'overlap': 0.25, 'k': 200} (millor de l'escombrat (split artist, sense K-fold)) · d=200 · 5 folds (agrupats per artista), els mateixos per a tots els valors.
- Protocol: validació creuada simple per valor d'hiperparàmetre (no imbricada). La mitjana del valor triat és lleugerament optimista; la xifra honesta és la del test (`03_comparacio_splits.py`).

| Model | Millor valor | Accuracy ± std | mín–màx folds | Macro F1 | Train | Train−val | Default | Δ vs default | Indistingibles del millor |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | max_features=0.3, min_samples_leaf=1 | 0.600 ± 0.086 | 0.529–0.745 | 0.597 | 1.000 | 0.400 | 0.584 (max_features=sqrt, min_samples_leaf=1) | +1.6 pts (supera el soroll) | 5/9 |
| SVM-RBF | C=1, gamma_f=0.03 | 0.596 ± 0.047 | 0.529–0.647 | 0.595 | 0.653 | 0.057 | 0.573 (C=10, gamma_f=1) | +2.4 pts (dins del soroll) | 10/12 |
| Regressió logística | C=0.01 | 0.576 ± 0.058 | 0.490–0.627 | 0.576 | 0.805 | 0.228 | 0.529 (C=1) | +4.7 pts (dins del soroll) | 5/6 |

## Comparació aparellada entre els millors (mateixos folds)

| A | B | Δ A−B (pts) | EE | A guanya | Veredicte |
|---|---|---|---|---|---|
| Random Forest | SVM-RBF | +0.4 | 5.1 | 2/5 folds | dins del soroll |
| Random Forest | Regressió logística | +2.4 | 3.5 | 3/5 folds | dins del soroll |
| SVM-RBF | Regressió logística | +2.0 | 2.2 | 4/5 folds | dins del soroll |

## Random Forest: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | max_features=0.3, min_samples_leaf=1 | 0.600 ± 0.086 | 0.529–0.745 | 1.000 | +0.0 (0.0) | millor |
| 2 | max_features=sqrt, min_samples_leaf=3 | 0.592 ± 0.068 | 0.529–0.706 | 0.988 | -0.8 (1.0) | indistingible del millor |
| 3 | max_features=0.1, min_samples_leaf=1 | 0.592 ± 0.085 | 0.510–0.725 | 1.000 | -0.8 (1.0) | indistingible del millor |
| 4 | max_features=sqrt, min_samples_leaf=1 (default) | 0.584 ± 0.074 | 0.510–0.706 | 1.000 | -1.6 (0.7) | pitjor |
| 5 | max_features=0.3, min_samples_leaf=5 | 0.584 ± 0.075 | 0.529–0.706 | 0.955 | -1.6 (1.0) | indistingible del millor |
| 6 | max_features=sqrt, min_samples_leaf=5 | 0.580 ± 0.072 | 0.529–0.706 | 0.932 | -2.0 (1.2) | indistingible del millor |
| 7 | max_features=0.1, min_samples_leaf=3 | 0.580 ± 0.085 | 0.510–0.725 | 0.987 | -2.0 (0.6) | pitjor |
| 8 | max_features=0.3, min_samples_leaf=3 | 0.580 ± 0.099 | 0.490–0.745 | 0.991 | -2.0 (0.6) | pitjor |
| 9 | max_features=0.1, min_samples_leaf=5 | 0.576 ± 0.074 | 0.529–0.706 | 0.938 | -2.4 (0.7) | pitjor |

## Regressió logística: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=0.01 | 0.576 ± 0.058 | 0.490–0.627 | 0.805 | +0.0 (0.0) | millor |
| 2 | C=0.001 | 0.573 ± 0.047 | 0.490–0.608 | 0.696 | -0.4 (1.8) | indistingible del millor |
| 3 | C=0.1 | 0.561 ± 0.074 | 0.431–0.608 | 0.965 | -1.6 (1.6) | indistingible del millor |
| 4 | C=1 (default) | 0.529 ± 0.069 | 0.451–0.627 | 1.000 | -4.7 (2.7) | indistingible del millor |
| 5 | C=10 | 0.529 ± 0.069 | 0.451–0.608 | 1.000 | -4.7 (3.4) | indistingible del millor |
| 6 | C=100 | 0.529 ± 0.060 | 0.431–0.588 | 1.000 | -4.7 (1.9) | pitjor |

## SVM-RBF: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=1, gamma_f=0.03 | 0.596 ± 0.047 | 0.529–0.647 | 0.653 | +0.0 (0.0) | millor |
| 2 | C=1, gamma_f=0.1 | 0.588 ± 0.065 | 0.490–0.667 | 0.675 | -0.8 (2.3) | indistingible del millor |
| 3 | C=100, gamma_f=1 | 0.576 ± 0.092 | 0.451–0.706 | 1.000 | -2.0 (4.2) | indistingible del millor |
| 4 | C=10, gamma_f=0.03 | 0.573 ± 0.049 | 0.490–0.608 | 0.738 | -2.4 (2.0) | indistingible del millor |
| 5 | C=10, gamma_f=0.1 | 0.573 ± 0.063 | 0.490–0.647 | 0.852 | -2.4 (3.1) | indistingible del millor |
| 6 | C=10, gamma_f=1 (default) | 0.573 ± 0.091 | 0.451–0.706 | 1.000 | -2.4 (4.2) | indistingible del millor |
| 7 | C=1, gamma_f=0.3 | 0.565 ± 0.064 | 0.490–0.647 | 0.756 | -3.1 (3.4) | indistingible del millor |
| 8 | C=1, gamma_f=1 | 0.557 ± 0.074 | 0.471–0.647 | 0.896 | -3.9 (4.1) | indistingible del millor |
| 9 | C=100, gamma_f=0.3 | 0.541 ± 0.067 | 0.431–0.608 | 1.000 | -5.5 (2.4) | pitjor |
| 10 | C=10, gamma_f=0.3 | 0.533 ± 0.064 | 0.471–0.627 | 0.969 | -6.3 (3.7) | indistingible del millor |
| 11 | C=100, gamma_f=0.1 | 0.529 ± 0.083 | 0.412–0.647 | 0.994 | -6.7 (3.7) | indistingible del millor |
| 12 | C=100, gamma_f=0.03 | 0.525 ± 0.049 | 0.451–0.588 | 0.936 | -7.1 (2.4) | pitjor |
