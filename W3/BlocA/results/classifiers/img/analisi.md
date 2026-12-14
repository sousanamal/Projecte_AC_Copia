# Anàlisi automàtica · classificadors (img)

_Xifres calculades automàticament; la interpretació va al README (D10)._

- Configuració BoAW: step=8, size=8, k=1000 (millor de l'escombrat K-fold) · d=1000 · 5 folds (els mateixos per a tots els valors).
- Protocol: **validació creuada simple per valor d'hiperparàmetre** (no imbricada). La mitjana del valor triat és lleugerament optimista; la xifra honesta és la del test (W4).

## El millor valor de cada model

| Model | Millor valor | Accuracy ± std | mín–màx folds | Macro F1 | Train | Train−val | Default W2 | Δ vs default | Valors indistingibles del millor |
|---|---|---|---|---|---|---|---|---|---|
| SVM-RBF | C=100, gamma_f=0.1 | 0.666 ± 0.040 | 0.629–0.722 | 0.662 | 0.999 | 0.334 | 0.662 (C=10, gamma_f=1) | +0.4 pts (dins del soroll) | 9/12 |
| Regressió logística | C=0.01 | 0.662 ± 0.041 | 0.612–0.718 | 0.660 | 0.993 | 0.331 | 0.644 (C=1) | +1.8 pts (supera el soroll) | 2/6 |
| Random Forest | max_features=sqrt, min_samples_leaf=1 | 0.629 ± 0.045 | 0.571–0.676 | 0.620 | 0.999 | 0.370 | 0.629 (max_features=sqrt, min_samples_leaf=1) | +0.0 pts (dins del soroll) | 8/9 |

## Comparació aparellada entre els millors (mateixos folds)

| A | B | Δ A−B (pts) | EE | A guanya | Veredicte |
|---|---|---|---|---|---|
| SVM-RBF | Regressió logística | +0.4 | 1.3 | 2/5 folds | dins del soroll |
| SVM-RBF | Random Forest | +3.7 | 2.7 | 4/5 folds | dins del soroll |
| Regressió logística | Random Forest | +3.3 | 1.7 | 4/5 folds | dins del soroll |

## Regressió logística: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=0.01 | 0.662 ± 0.041 | 0.612–0.718 | 0.993 | +0.0 (0.0) | millor |
| 2 | C=10 | 0.651 ± 0.032 | 0.624–0.700 | 0.999 | -1.1 (0.9) | indistingible del millor |
| 3 | C=0.1 | 0.648 ± 0.043 | 0.594–0.700 | 0.999 | -1.4 (0.4) | pitjor |
| 4 | C=1 (W2) | 0.644 ± 0.035 | 0.606–0.682 | 0.999 | -1.8 (0.6) | pitjor |
| 5 | C=100 | 0.629 ± 0.019 | 0.606–0.651 | 0.999 | -3.3 (1.3) | pitjor |
| 6 | C=0.001 | 0.624 ± 0.036 | 0.571–0.659 | 0.822 | -3.8 (0.9) | pitjor |

## Random Forest: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | max_features=sqrt, min_samples_leaf=1 (W2) | 0.629 ± 0.045 | 0.571–0.676 | 0.999 | +0.0 (0.0) | millor |
| 2 | max_features=0.3, min_samples_leaf=3 | 0.627 ± 0.043 | 0.559–0.671 | 0.995 | -0.2 (0.7) | indistingible del millor |
| 3 | max_features=0.1, min_samples_leaf=3 | 0.625 ± 0.046 | 0.547–0.665 | 0.996 | -0.3 (1.1) | indistingible del millor |
| 4 | max_features=0.1, min_samples_leaf=1 | 0.624 ± 0.036 | 0.571–0.659 | 0.999 | -0.5 (0.8) | indistingible del millor |
| 5 | max_features=sqrt, min_samples_leaf=3 | 0.621 ± 0.039 | 0.553–0.645 | 0.995 | -0.8 (1.4) | indistingible del millor |
| 6 | max_features=0.3, min_samples_leaf=1 | 0.618 ± 0.047 | 0.553–0.682 | 0.999 | -1.1 (1.0) | indistingible del millor |
| 7 | max_features=0.3, min_samples_leaf=5 | 0.617 ± 0.038 | 0.553–0.653 | 0.966 | -1.2 (0.9) | indistingible del millor |
| 8 | max_features=0.1, min_samples_leaf=5 | 0.609 ± 0.050 | 0.524–0.647 | 0.965 | -2.0 (1.3) | indistingible del millor |
| 9 | max_features=sqrt, min_samples_leaf=5 | 0.608 ± 0.039 | 0.553–0.647 | 0.961 | -2.1 (0.4) | pitjor |

## SVM-RBF: tots els valors provats

| # | Valor | Accuracy ± std | mín–màx | Train | Δ vs millor (EE) | Veredicte |
|---|---|---|---|---|---|---|
| 1 | C=100, gamma_f=0.1 | 0.666 ± 0.040 | 0.629–0.722 | 0.999 | +0.0 (0.0) | millor |
| 2 | C=100, gamma_f=0.3 | 0.664 ± 0.043 | 0.629–0.722 | 0.999 | -0.1 (0.2) | indistingible del millor |
| 3 | C=10, gamma_f=0.3 | 0.663 ± 0.044 | 0.629–0.722 | 0.999 | -0.2 (0.3) | indistingible del millor |
| 4 | C=10, gamma_f=1 (W2) | 0.662 ± 0.049 | 0.612–0.722 | 0.999 | -0.4 (0.7) | indistingible del millor |
| 5 | C=100, gamma_f=1 | 0.662 ± 0.049 | 0.612–0.722 | 0.999 | -0.4 (0.7) | indistingible del millor |
| 6 | C=10, gamma_f=0.1 | 0.661 ± 0.054 | 0.612–0.724 | 0.961 | -0.5 (1.0) | indistingible del millor |
| 7 | C=100, gamma_f=0.03 | 0.658 ± 0.049 | 0.600–0.716 | 0.999 | -0.7 (0.8) | indistingible del millor |
| 8 | C=1, gamma_f=1 | 0.653 ± 0.032 | 0.612–0.676 | 0.961 | -1.3 (1.5) | indistingible del millor |
| 9 | C=10, gamma_f=0.03 | 0.637 ± 0.041 | 0.588–0.682 | 0.814 | -2.8 (1.5) | indistingible del millor |
| 10 | C=1, gamma_f=0.3 | 0.628 ± 0.041 | 0.565–0.671 | 0.799 | -3.8 (1.5) | pitjor |
| 11 | C=1, gamma_f=0.1 | 0.592 ± 0.043 | 0.529–0.641 | 0.680 | -7.3 (1.8) | pitjor |
| 12 | C=1, gamma_f=0.03 | 0.537 ± 0.068 | 0.447–0.604 | 0.600 | -12.8 (2.0) | pitjor |

Lectura: si molts valors són «indistingibles del millor», la superfície és plana i l'elecció concreta importa poc; llavors convé el valor més regularitzat/senzill d'entre els indistingibles. Una std entre folds més petita indica un model més estable.
