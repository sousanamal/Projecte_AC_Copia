# Classificadors · mfcc · split artist

- Configuració BoAW: {'n_fft': 256, 'overlap': 0.75, 'k': 1000} (millor de l'escombrat (split artist, sense K-fold)) · d=1000 · 5 folds (agrupats per artista), els mateixos per a tots els valors.
- Protocol: validació creuada simple per valor d'hiperparàmetre (no imbricada). La mitjana del valor triat és lleugerament optimista; la xifra honesta és la del test (`03_comparacio_splits.py`).

| Model | Millor valor | Accuracy ± std | mín–màx folds | Macro F1 | Train | Train−val | Default | Δ vs default | Indistingibles del millor |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | max_features=sqrt, min_samples_leaf=1 | 0.635 ± 0.112 | 0.510–0.784 | 0.633 | 1.000 | 0.365 | 0.635 (max_features=sqrt, min_samples_leaf=1) | +0.0 pts (dins del soroll) | 6/9 |
| SVM-RBF | C=1, gamma_f=0.1 | 0.612 ± 0.080 | 0.490–0.706 | 0.610 | 0.756 | 0.144 | 0.557 (C=10, gamma_f=1) | +5.5 pts (supera el soroll) | 5/12 |
| Regressió logística | C=0.001 | 0.588 ± 0.103 | 0.451–0.706 | 0.583 | 0.897 | 0.309 | 0.522 (C=1) | +6.7 pts (supera el soroll) | 1/6 |

## Comparació aparellada entre els millors (mateixos folds)

| A | B | Δ A−B (pts) | EE | A guanya | Veredicte |
|---|---|---|---|---|---|
| Random Forest | SVM-RBF | +2.4 | 2.9 | 3/5 folds | dins del soroll |
| Random Forest | Regressió logística | +4.7 | 2.0 | 4/5 folds | supera el soroll |
| SVM-RBF | Regressió logística | +2.4 | 1.4 | 3/5 folds | dins del soroll |

## Random Forest: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | max_features=sqrt, min_samples_leaf=1 (default) | 0.635 ± 0.112 | 0.510–0.784 | 1.000 | +0.0 (0.0) | millor |
| 2 | max_features=0.1, min_samples_leaf=1 | 0.624 ± 0.099 | 0.510–0.725 | 1.000 | -1.2 (1.8) | indistingible del millor |
| 3 | max_features=0.1, min_samples_leaf=3 | 0.624 ± 0.085 | 0.529–0.725 | 0.997 | -1.2 (1.3) | indistingible del millor |
| 4 | max_features=sqrt, min_samples_leaf=3 | 0.620 ± 0.104 | 0.510–0.745 | 0.996 | -1.6 (0.7) | pitjor |
| 5 | max_features=sqrt, min_samples_leaf=5 | 0.620 ± 0.111 | 0.490–0.745 | 0.962 | -1.6 (1.1) | indistingible del millor |
| 6 | max_features=0.3, min_samples_leaf=5 | 0.620 ± 0.089 | 0.529–0.725 | 0.977 | -1.6 (1.3) | indistingible del millor |
| 7 | max_features=0.3, min_samples_leaf=3 | 0.620 ± 0.112 | 0.490–0.765 | 0.997 | -1.6 (0.4) | pitjor |
| 8 | max_features=0.1, min_samples_leaf=5 | 0.616 ± 0.104 | 0.490–0.725 | 0.974 | -2.0 (1.1) | indistingible del millor |
| 9 | max_features=0.3, min_samples_leaf=1 | 0.600 ± 0.099 | 0.490–0.745 | 1.000 | -3.5 (1.1) | pitjor |

## Regressió logística: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=0.001 | 0.588 ± 0.103 | 0.451–0.706 | 0.897 | +0.0 (0.0) | millor |
| 2 | C=0.01 | 0.541 ± 0.102 | 0.412–0.667 | 0.999 | -4.7 (0.5) | pitjor |
| 3 | C=10 | 0.525 ± 0.120 | 0.392–0.667 | 1.000 | -6.3 (2.1) | pitjor |
| 4 | C=100 | 0.525 ± 0.114 | 0.392–0.647 | 1.000 | -6.3 (2.0) | pitjor |
| 5 | C=1 (default) | 0.522 ± 0.104 | 0.412–0.647 | 1.000 | -6.7 (1.6) | pitjor |
| 6 | C=0.1 | 0.518 ± 0.104 | 0.392–0.627 | 1.000 | -7.1 (0.8) | pitjor |

## SVM-RBF: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=1, gamma_f=0.1 | 0.612 ± 0.080 | 0.490–0.706 | 0.756 | +0.0 (0.0) | millor |
| 2 | C=1, gamma_f=0.03 | 0.612 ± 0.070 | 0.510–0.706 | 0.743 | -0.0 (1.1) | indistingible del millor |
| 3 | C=10, gamma_f=0.03 | 0.592 ± 0.096 | 0.471–0.686 | 0.877 | -2.0 (1.6) | indistingible del millor |
| 4 | C=1, gamma_f=0.3 | 0.584 ± 0.095 | 0.490–0.706 | 0.864 | -2.7 (1.9) | indistingible del millor |
| 5 | C=1, gamma_f=1 | 0.584 ± 0.103 | 0.451–0.725 | 0.975 | -2.7 (3.2) | indistingible del millor |
| 6 | C=10, gamma_f=1 (default) | 0.557 ± 0.116 | 0.431–0.706 | 1.000 | -5.5 (2.7) | pitjor |
| 7 | C=100, gamma_f=1 | 0.557 ± 0.116 | 0.431–0.706 | 1.000 | -5.5 (2.7) | pitjor |
| 8 | C=10, gamma_f=0.1 | 0.549 ± 0.118 | 0.412–0.667 | 0.976 | -6.3 (2.6) | pitjor |
| 9 | C=10, gamma_f=0.3 | 0.525 ± 0.124 | 0.373–0.686 | 1.000 | -8.6 (3.4) | pitjor |
| 10 | C=100, gamma_f=0.3 | 0.522 ± 0.129 | 0.373–0.706 | 1.000 | -9.0 (3.5) | pitjor |
| 11 | C=100, gamma_f=0.03 | 0.510 ± 0.112 | 0.392–0.667 | 1.000 | -10.2 (2.7) | pitjor |
| 12 | C=100, gamma_f=0.1 | 0.510 ± 0.115 | 0.373–0.667 | 1.000 | -10.2 (3.1) | pitjor |
