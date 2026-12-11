# Anàlisi automàtica · classificadors (mfcc)

_Xifres calculades automàticament; la interpretació va al README (D10)._

- Configuració: {'n_fft': 512, 'overlap': 0.75, 'k': 2000} (millor de l'escombrat K-fold) · d=2000 · folds exteriors=5 · cerca interior=3 folds (imbricat)

| Model | Variant | Accuracy (± std folds) | Macro F1 | Train | Train−val |
|---|---|---|---|---|---|
| Random Forest | default | 0.682 ± 0.034 | 0.680 | 1.000 | 0.318 |
| Random Forest | ajustat | 0.673 ± 0.033 | 0.671 | 0.997 | 0.324 |
| SVM-RBF | ajustat | 0.664 ± 0.034 | 0.664 | 0.880 | 0.216 |
| Regressió logística | ajustat | 0.657 ± 0.040 | 0.656 | 0.896 | 0.239 |
| SVM-RBF | default | 0.638 ± 0.033 | 0.638 | 1.000 | 0.362 |
| Regressió logística | default | 0.612 ± 0.037 | 0.612 | 1.000 | 0.388 |

## Millora de l'ajust (ajustat − default, aparellat per folds)

| Model | Δ (pts) | EE | ajustat millor en | veredicte |
|---|---|---|---|---|
| Random Forest | -0.9 | 0.2 | 0/5 folds | supera el soroll |
| Regressió logística | +4.4 | 0.3 | 5/5 folds | supera el soroll |
| SVM-RBF | +2.7 | 0.5 | 5/5 folds | supera el soroll |

## Hiperparàmetres triats a cada fold (cerca interior)

**Random Forest**
- 2/5 folds: `[('max_depth', None), ('max_features', 'sqrt'), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', 20), ('max_features', 'sqrt'), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', 20), ('max_features', 'sqrt'), ('min_samples_leaf', 3)]`
- 1/5 folds: `[('max_depth', None), ('max_features', 0.3), ('min_samples_leaf', 3)]`

**Regressió logística**
- 5/5 folds: `[('logisticregression__C', 0.001)]`

**SVM-RBF**
- 3/5 folds: `[('svc__C', 10), ('svc__gamma', 5e-05)]`
- 1/5 folds: `[('svc__C', 1), ('svc__gamma', 5e-05)]`
- 1/5 folds: `[('svc__C', 1), ('svc__gamma', 0.00015)]`

## Ajust final amb tot train+validation (accuracy de CV OPTIMISTA, només per triar)

- Random Forest: `{'max_depth': None, 'max_features': 0.3, 'min_samples_leaf': 1}` · CV=0.706
- Regressió logística: `{'logisticregression__C': 0.001}` · CV=0.695
- SVM-RBF: `{'svc__C': 1, 'svc__gamma': 0.00015}` · CV=0.676

Si els hiperparàmetres canvien molt entre folds, la superfície és plana i el «millor» és inestable. Cap model s'avalua al test.
