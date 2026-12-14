# Anàlisi automàtica · classificadors (mel)

_Xifres calculades automàticament; la interpretació va al README (D10)._

- Configuració BoAW: n_fft=256, ov=50%, k=2000 (millor de l'escombrat K-fold) · d=2000 · 5 folds (els mateixos per a tots els valors).
- Protocol: **validació creuada simple per valor d'hiperparàmetre** (no imbricada). La mitjana del valor triat és lleugerament optimista; la xifra honesta és la del test (W4).

## El millor valor de cada model

| Model | Millor valor | Accuracy ± std | mín–màx folds | Macro F1 | Train | Train−val | Default W2 | Δ vs default | Valors indistingibles del millor |
|---|---|---|---|---|---|---|---|---|---|
| SVM-RBF | C=10, gamma_f=0.3 | 0.718 ± 0.022 | 0.682–0.741 | 0.717 | 0.999 | 0.281 | 0.674 (C=10, gamma_f=1) | +4.5 pts (supera el soroll) | 5/12 |
| Regressió logística | C=1 | 0.707 ± 0.033 | 0.676–0.759 | 0.704 | 0.999 | 0.292 | 0.707 (C=1) | +0.0 pts (dins del soroll) | 6/6 |
| Random Forest | max_features=0.1, min_samples_leaf=1 | 0.667 ± 0.049 | 0.600–0.718 | 0.658 | 0.999 | 0.332 | 0.665 (max_features=sqrt, min_samples_leaf=1) | +0.1 pts (dins del soroll) | 7/9 |

## Comparació aparellada entre els millors (mateixos folds)

| A | B | Δ A−B (pts) | EE | A guanya | Veredicte |
|---|---|---|---|---|---|
| SVM-RBF | Regressió logística | +1.2 | 1.3 | 4/5 folds | dins del soroll |
| SVM-RBF | Random Forest | +5.2 | 1.4 | 5/5 folds | supera el soroll |
| Regressió logística | Random Forest | +4.0 | 1.5 | 4/5 folds | supera el soroll |

## Regressió logística: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=1 (W2) | 0.707 ± 0.033 | 0.676–0.759 | 0.999 | +0.0 (0.0) | millor |
| 2 | C=0.1 | 0.706 ± 0.039 | 0.676–0.771 | 0.999 | -0.1 (0.5) | indistingible del millor |
| 3 | C=10 | 0.704 ± 0.027 | 0.671–0.729 | 0.999 | -0.2 (0.8) | indistingible del millor |
| 4 | C=0.01 | 0.703 ± 0.035 | 0.669–0.759 | 0.999 | -0.4 (0.4) | indistingible del millor |
| 5 | C=100 | 0.703 ± 0.031 | 0.669–0.735 | 0.999 | -0.4 (1.2) | indistingible del millor |
| 6 | C=0.001 | 0.694 ± 0.039 | 0.653–0.741 | 0.934 | -1.3 (0.8) | indistingible del millor |

## Random Forest: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | max_features=0.1, min_samples_leaf=1 | 0.667 ± 0.049 | 0.600–0.718 | 0.999 | +0.0 (0.0) | millor |
| 2 | max_features=sqrt, min_samples_leaf=1 (W2) | 0.665 ± 0.048 | 0.606–0.724 | 0.999 | -0.1 (0.3) | indistingible del millor |
| 3 | max_features=0.1, min_samples_leaf=3 | 0.663 ± 0.040 | 0.606–0.718 | 0.994 | -0.3 (1.1) | indistingible del millor |
| 4 | max_features=0.3, min_samples_leaf=3 | 0.662 ± 0.029 | 0.624–0.700 | 0.994 | -0.5 (1.6) | indistingible del millor |
| 5 | max_features=0.3, min_samples_leaf=1 | 0.661 ± 0.031 | 0.618–0.700 | 0.999 | -0.6 (1.3) | indistingible del millor |
| 6 | max_features=0.1, min_samples_leaf=5 | 0.658 ± 0.045 | 0.594–0.706 | 0.979 | -0.8 (0.5) | indistingible del millor |
| 7 | max_features=sqrt, min_samples_leaf=3 | 0.650 ± 0.044 | 0.594–0.712 | 0.991 | -1.6 (0.8) | pitjor |
| 8 | max_features=sqrt, min_samples_leaf=5 | 0.647 ± 0.051 | 0.604–0.724 | 0.973 | -2.0 (1.4) | indistingible del millor |
| 9 | max_features=0.3, min_samples_leaf=5 | 0.642 ± 0.039 | 0.588–0.694 | 0.980 | -2.5 (0.8) | pitjor |

## SVM-RBF: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=10, gamma_f=0.3 | 0.718 ± 0.022 | 0.682–0.741 | 0.999 | +0.0 (0.0) | millor |
| 2 | C=10, gamma_f=0.1 | 0.718 ± 0.032 | 0.671–0.753 | 0.972 | -0.0 (0.6) | indistingible del millor |
| 3 | C=100, gamma_f=0.3 | 0.717 ± 0.022 | 0.682–0.735 | 0.999 | -0.1 (0.3) | indistingible del millor |
| 4 | C=100, gamma_f=0.1 | 0.714 ± 0.026 | 0.676–0.741 | 0.999 | -0.5 (0.8) | indistingible del millor |
| 5 | C=100, gamma_f=0.03 | 0.714 ± 0.031 | 0.676–0.747 | 0.999 | -0.5 (1.0) | indistingible del millor |
| 6 | C=10, gamma_f=1 (W2) | 0.674 ± 0.023 | 0.647–0.694 | 0.999 | -4.5 (0.8) | pitjor |
| 7 | C=100, gamma_f=1 | 0.674 ± 0.023 | 0.647–0.694 | 0.999 | -4.5 (0.8) | pitjor |
| 8 | C=10, gamma_f=0.03 | 0.674 ± 0.036 | 0.635–0.712 | 0.884 | -4.5 (1.0) | pitjor |
| 9 | C=1, gamma_f=1 | 0.644 ± 0.025 | 0.612–0.671 | 0.963 | -7.4 (0.5) | pitjor |
| 10 | C=1, gamma_f=0.3 | 0.635 ± 0.035 | 0.594–0.676 | 0.867 | -8.4 (1.0) | pitjor |
| 11 | C=1, gamma_f=0.1 | 0.594 ± 0.038 | 0.547–0.641 | 0.745 | -12.5 (1.1) | pitjor |
| 12 | C=1, gamma_f=0.03 | 0.539 ± 0.046 | 0.482–0.606 | 0.639 | -17.9 (1.3) | pitjor |

Lectura: si molts valors són «indistingibles del millor», la superfície és plana i l'elecció concreta importa poc; llavors convé el valor més regularitzat/senzill d'entre els indistingibles. Una std entre folds més petita indica un model més estable.
