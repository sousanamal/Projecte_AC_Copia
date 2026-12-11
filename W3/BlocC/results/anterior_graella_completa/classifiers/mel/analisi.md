# Anàlisi automàtica · classificadors (mel)

_Xifres calculades automàticament; la interpretació va al README (D10)._

- Configuració: {'n_fft': 1024, 'overlap': 0.75, 'k': 2000} (millor de l'escombrat K-fold) · d=2000 · folds exteriors=5 · cerca interior=3 folds (imbricat)

| Model | Variant | Accuracy (± std folds) | Macro F1 | Train | Train−val |
|---|---|---|---|---|---|
| Random Forest | ajustat | 0.666 ± 0.024 | 0.664 | 0.996 | 0.330 |
| Regressió logística | ajustat | 0.657 ± 0.025 | 0.655 | 0.902 | 0.245 |
| Random Forest | default | 0.656 ± 0.026 | 0.654 | 1.000 | 0.344 |
| SVM-RBF | ajustat | 0.651 ± 0.022 | 0.651 | 0.893 | 0.241 |
| SVM-RBF | default | 0.625 ± 0.025 | 0.627 | 1.000 | 0.374 |
| Regressió logística | default | 0.596 ± 0.014 | 0.594 | 1.000 | 0.404 |

## Millora de l'ajust (ajustat − default, aparellat per folds)

| Model | Δ (pts) | EE | ajustat millor en | veredicte |
|---|---|---|---|---|
| Random Forest | +0.9 | 0.4 | 4/5 folds | supera el soroll |
| Regressió logística | +6.2 | 1.0 | 5/5 folds | supera el soroll |
| SVM-RBF | +2.6 | 0.7 | 5/5 folds | supera el soroll |

## Hiperparàmetres triats a cada fold (cerca interior)

**Random Forest**
- 2/5 folds: `[('max_depth', None), ('max_features', 0.1), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', None), ('max_features', 0.3), ('min_samples_leaf', 3)]`
- 1/5 folds: `[('max_depth', 20), ('max_features', 0.3), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', None), ('max_features', 0.3), ('min_samples_leaf', 1)]`

**Regressió logística**
- 5/5 folds: `[('logisticregression__C', 0.001)]`

**SVM-RBF**
- 3/5 folds: `[('svc__C', 10), ('svc__gamma', 5e-05)]`
- 2/5 folds: `[('svc__C', 1), ('svc__gamma', 0.00015)]`

## Ajust final amb tot train+validation (accuracy de CV OPTIMISTA, només per triar)

- Random Forest: `{'max_depth': None, 'max_features': 0.3, 'min_samples_leaf': 1}` · CV=0.681
- Regressió logística: `{'logisticregression__C': 0.001}` · CV=0.667
- SVM-RBF: `{'svc__C': 1, 'svc__gamma': 0.00015}` · CV=0.675

Si els hiperparàmetres canvien molt entre folds, la superfície és plana i el «millor» és inestable. Cap model s'avalua al test.
