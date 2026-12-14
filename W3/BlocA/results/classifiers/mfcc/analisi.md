# Anàlisi automàtica · classificadors (mfcc)

_Xifres calculades automàticament; la interpretació va al README (D10)._

- Configuració BoAW: n_fft=256, ov=50%, k=3000 (millor de l'escombrat K-fold) · d=3000 · 5 folds (els mateixos per a tots els valors).
- Protocol: **validació creuada simple per valor d'hiperparàmetre** (no imbricada). La mitjana del valor triat és lleugerament optimista; la xifra honesta és la del test (W4).

## El millor valor de cada model

| Model | Millor valor | Accuracy ± std | mín–màx folds | Macro F1 | Train | Train−val | Default W2 | Δ vs default | Valors indistingibles del millor |
|---|---|---|---|---|---|---|---|---|---|
| Regressió logística | C=0.01 | 0.761 ± 0.030 | 0.729–0.788 | 0.761 | 0.999 | 0.238 | 0.751 (C=1) | +0.9 pts (dins del soroll) | 5/6 |
| SVM-RBF | C=10, gamma_f=0.3 | 0.756 ± 0.037 | 0.706–0.794 | 0.755 | 0.999 | 0.243 | 0.746 (C=10, gamma_f=1) | +1.1 pts (supera el soroll) | 5/12 |
| Random Forest | max_features=0.1, min_samples_leaf=1 | 0.689 ± 0.033 | 0.657–0.741 | 0.683 | 0.999 | 0.310 | 0.688 (max_features=sqrt, min_samples_leaf=1) | +0.1 pts (dins del soroll) | 6/9 |

## Comparació aparellada entre els millors (mateixos folds)

| A | B | Δ A−B (pts) | EE | A guanya | Veredicte |
|---|---|---|---|---|---|
| Regressió logística | SVM-RBF | +0.5 | 0.8 | 3/5 folds | dins del soroll |
| Regressió logística | Random Forest | +7.2 | 1.7 | 5/5 folds | supera el soroll |
| SVM-RBF | Random Forest | +6.7 | 1.4 | 5/5 folds | supera el soroll |

## Regressió logística: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=0.01 | 0.761 ± 0.030 | 0.729–0.788 | 0.999 | +0.0 (0.0) | millor |
| 2 | C=0.1 | 0.760 ± 0.022 | 0.735–0.782 | 0.999 | -0.1 (0.4) | indistingible del millor |
| 3 | C=10 | 0.757 ± 0.027 | 0.729–0.800 | 0.999 | -0.4 (0.8) | indistingible del millor |
| 4 | C=100 | 0.753 ± 0.029 | 0.724–0.800 | 0.999 | -0.8 (0.9) | indistingible del millor |
| 5 | C=1 (W2) | 0.751 ± 0.022 | 0.724–0.776 | 0.999 | -0.9 (0.5) | indistingible del millor |
| 6 | C=0.001 | 0.733 ± 0.029 | 0.688–0.759 | 0.968 | -2.8 (0.8) | pitjor |

## Random Forest: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | max_features=0.1, min_samples_leaf=1 | 0.689 ± 0.033 | 0.657–0.741 | 0.999 | +0.0 (0.0) | millor |
| 2 | max_features=sqrt, min_samples_leaf=1 (W2) | 0.688 ± 0.023 | 0.671–0.724 | 0.999 | -0.1 (0.6) | indistingible del millor |
| 3 | max_features=0.3, min_samples_leaf=1 | 0.684 ± 0.015 | 0.671–0.706 | 0.999 | -0.5 (1.0) | indistingible del millor |
| 4 | max_features=0.1, min_samples_leaf=3 | 0.678 ± 0.031 | 0.647–0.724 | 0.994 | -1.1 (0.8) | indistingible del millor |
| 5 | max_features=sqrt, min_samples_leaf=3 | 0.677 ± 0.018 | 0.659–0.706 | 0.994 | -1.2 (0.9) | indistingible del millor |
| 6 | max_features=0.3, min_samples_leaf=3 | 0.677 ± 0.027 | 0.647–0.712 | 0.996 | -1.2 (1.0) | indistingible del millor |
| 7 | max_features=0.1, min_samples_leaf=5 | 0.669 ± 0.018 | 0.647–0.688 | 0.982 | -2.0 (1.0) | pitjor |
| 8 | max_features=0.3, min_samples_leaf=5 | 0.667 ± 0.022 | 0.647–0.700 | 0.985 | -2.2 (0.7) | pitjor |
| 9 | max_features=sqrt, min_samples_leaf=5 | 0.660 ± 0.030 | 0.629–0.694 | 0.975 | -2.9 (1.0) | pitjor |

## SVM-RBF: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=10, gamma_f=0.3 | 0.756 ± 0.037 | 0.706–0.794 | 0.999 | +0.0 (0.0) | millor |
| 2 | C=100, gamma_f=0.3 | 0.755 ± 0.039 | 0.700–0.794 | 0.999 | -0.1 (0.1) | indistingible del millor |
| 3 | C=100, gamma_f=0.03 | 0.755 ± 0.034 | 0.712–0.794 | 0.999 | -0.1 (0.5) | indistingible del millor |
| 4 | C=100, gamma_f=0.1 | 0.753 ± 0.039 | 0.694–0.782 | 0.999 | -0.4 (0.4) | indistingible del millor |
| 5 | C=10, gamma_f=0.1 | 0.748 ± 0.037 | 0.688–0.788 | 0.984 | -0.8 (0.9) | indistingible del millor |
| 6 | C=10, gamma_f=1 (W2) | 0.746 ± 0.033 | 0.694–0.771 | 0.999 | -1.1 (0.4) | pitjor |
| 7 | C=100, gamma_f=1 | 0.746 ± 0.033 | 0.694–0.771 | 0.999 | -1.1 (0.4) | pitjor |
| 8 | C=10, gamma_f=0.03 | 0.708 ± 0.038 | 0.671–0.765 | 0.900 | -4.8 (1.6) | pitjor |
| 9 | C=1, gamma_f=1 | 0.701 ± 0.038 | 0.659–0.747 | 0.974 | -5.5 (0.6) | pitjor |
| 10 | C=1, gamma_f=0.3 | 0.676 ± 0.052 | 0.606–0.753 | 0.879 | -8.0 (1.6) | pitjor |
| 11 | C=1, gamma_f=0.1 | 0.594 ± 0.023 | 0.559–0.612 | 0.729 | -16.3 (1.1) | pitjor |
| 12 | C=1, gamma_f=0.03 | 0.490 ± 0.029 | 0.453–0.527 | 0.580 | -26.6 (1.1) | pitjor |

Lectura: si molts valors són «indistingibles del millor», la superfície és plana i l'elecció concreta importa poc; llavors convé el valor més regularitzat/senzill d'entre els indistingibles. Una std entre folds més petita indica un model més estable.
