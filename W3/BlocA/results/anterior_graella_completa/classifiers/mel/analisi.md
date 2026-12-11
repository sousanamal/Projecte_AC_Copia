# Anàlisi automàtica · classificadors (mel)

_Xifres calculades automàticament; la interpretació va al README (D10)._

- Configuració: {'n_fft': 1024, 'overlap': 0.75, 'k': 1000} (millor de l'escombrat K-fold) · d=1000 · folds exteriors=5 · cerca interior=3 folds (imbricat)

| Model | Variant | Accuracy (± std folds) | Macro F1 | Train | Train−val |
|---|---|---|---|---|---|
| Regressió logística | ajustat | 0.688 ± 0.020 | 0.688 | 0.966 | 0.279 |
| Regressió logística | default | 0.684 ± 0.030 | 0.685 | 0.999 | 0.315 |
| SVM-RBF | ajustat | 0.677 ± 0.038 | 0.677 | 0.967 | 0.290 |
| Random Forest | ajustat | 0.674 ± 0.045 | 0.669 | 0.998 | 0.324 |
| SVM-RBF | default | 0.673 ± 0.029 | 0.670 | 0.999 | 0.327 |
| Random Forest | default | 0.667 ± 0.048 | 0.657 | 0.999 | 0.332 |

## Millora de l'ajust (ajustat − default, aparellat per folds)

| Model | Δ (pts) | EE | ajustat millor en | veredicte |
|---|---|---|---|---|
| Random Forest | +0.7 | 0.6 | 3/5 folds | dins del soroll |
| Regressió logística | +0.4 | 0.7 | 2/5 folds | dins del soroll |
| SVM-RBF | +0.5 | 0.7 | 3/5 folds | dins del soroll |

## Hiperparàmetres triats a cada fold (cerca interior)

**Random Forest**
- 2/5 folds: `[('max_depth', 20), ('max_features', 'sqrt'), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', 20), ('max_features', 0.1), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', 20), ('max_features', 0.3), ('min_samples_leaf', 3)]`
- 1/5 folds: `[('max_depth', 20), ('max_features', 0.3), ('min_samples_leaf', 1)]`

**Regressió logística**
- 4/5 folds: `[('logisticregression__C', 0.01)]`
- 1/5 folds: `[('logisticregression__C', 0.001)]`

**SVM-RBF**
- 5/5 folds: `[('svc__C', 10), ('svc__gamma', 0.0001)]`

## Ajust final amb tot train+validation (accuracy de CV OPTIMISTA, només per triar)

- Random Forest: `{'max_depth': 20, 'max_features': 0.1, 'min_samples_leaf': 1}` · CV=0.664
- Regressió logística: `{'logisticregression__C': 0.01}` · CV=0.676
- SVM-RBF: `{'svc__C': 10, 'svc__gamma': 0.0001}` · CV=0.673

Si els hiperparàmetres canvien molt entre folds, la superfície és plana i el «millor» és inestable. Cap model s'avalua al test.
