# Anàlisi automàtica · classificadors (img)

_Xifres calculades automàticament; la interpretació va al README (D10)._

- Configuració: {'n_fft': 0, 'overlap': 0.0, 'k': 500} (millor de l'escombrat K-fold) · d=500 · folds exteriors=5 · cerca interior=3 folds (imbricat)

| Model | Variant | Accuracy (± std folds) | Macro F1 | Train | Train−val |
|---|---|---|---|---|---|
| Regressió logística | ajustat | 0.578 ± 0.060 | 0.574 | 0.829 | 0.251 |
| SVM-RBF | default | 0.578 ± 0.040 | 0.574 | 0.999 | 0.421 |
| SVM-RBF | ajustat | 0.574 ± 0.046 | 0.571 | 0.909 | 0.336 |
| Random Forest | default | 0.570 ± 0.040 | 0.560 | 0.999 | 0.429 |
| Random Forest | ajustat | 0.563 ± 0.042 | 0.553 | 0.999 | 0.436 |
| Regressió logística | default | 0.535 ± 0.042 | 0.536 | 0.999 | 0.464 |

## Millora de l'ajust (ajustat − default, aparellat per folds)

| Model | Δ (pts) | EE | ajustat millor en | veredicte |
|---|---|---|---|---|
| Random Forest | -0.7 | 0.5 | 2/5 folds | dins del soroll |
| Regressió logística | +4.4 | 1.9 | 4/5 folds | supera el soroll |
| SVM-RBF | -0.5 | 0.9 | 1/5 folds | dins del soroll |

## Hiperparàmetres triats a cada fold (cerca interior)

**Random Forest**
- 3/5 folds: `[('max_depth', None), ('max_features', 'sqrt'), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', 20), ('max_features', 0.1), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', 20), ('max_features', 0.3), ('min_samples_leaf', 1)]`

**Regressió logística**
- 4/5 folds: `[('logisticregression__C', 0.01)]`
- 1/5 folds: `[('logisticregression__C', 0.001)]`

**SVM-RBF**
- 2/5 folds: `[('svc__C', 10), ('svc__gamma', 0.0002)]`
- 1/5 folds: `[('svc__C', 1), ('svc__gamma', 0.002)]`
- 1/5 folds: `[('svc__C', 10), ('svc__gamma', 0.002)]`
- 1/5 folds: `[('svc__C', 10), ('svc__gamma', 0.0006)]`

## Ajust final amb tot train+validation (accuracy de CV OPTIMISTA, només per triar)

- Random Forest: `{'max_depth': 20, 'max_features': 0.3, 'min_samples_leaf': 1}` · CV=0.592
- Regressió logística: `{'logisticregression__C': 0.01}` · CV=0.587
- SVM-RBF: `{'svc__C': 10, 'svc__gamma': 0.0002}` · CV=0.596

Si els hiperparàmetres canvien molt entre folds, la superfície és plana i el «millor» és inestable. Cap model s'avalua al test.
