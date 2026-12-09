# Anàlisi automàtica · classificadors (mfcc)

_Xifres calculades automàticament; la interpretació va al README (D10)._

- Configuració: {'n_fft': 256, 'overlap': 0.5, 'k': 1000} (millor de l'escombrat K-fold) · d=1000 · folds exteriors=5 · cerca interior=3 folds (imbricat)

| Model | Variant | Accuracy (± std folds) | Macro F1 | Train | Train−val |
|---|---|---|---|---|---|
| Regressió logística | ajustat | 0.735 ± 0.034 | 0.735 | 0.997 | 0.262 |
| SVM-RBF | ajustat | 0.735 ± 0.021 | 0.736 | 0.976 | 0.241 |
| SVM-RBF | default | 0.729 ± 0.037 | 0.727 | 0.999 | 0.270 |
| Regressió logística | default | 0.728 ± 0.027 | 0.729 | 0.999 | 0.271 |
| Random Forest | default | 0.695 ± 0.038 | 0.688 | 0.999 | 0.304 |
| Random Forest | ajustat | 0.681 ± 0.018 | 0.675 | 0.997 | 0.317 |

## Millora de l'ajust (ajustat − default, aparellat per folds)

| Model | Δ (pts) | EE | ajustat millor en | veredicte |
|---|---|---|---|---|
| Random Forest | -1.4 | 1.1 | 1/5 folds | dins del soroll |
| Regressió logística | +0.7 | 0.6 | 3/5 folds | dins del soroll |
| SVM-RBF | +0.6 | 1.2 | 3/5 folds | dins del soroll |

## Hiperparàmetres triats a cada fold (cerca interior)

**Random Forest**
- 2/5 folds: `[('max_depth', None), ('max_features', 0.3), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', None), ('max_features', 0.1), ('min_samples_leaf', 1)]`
- 1/5 folds: `[('max_depth', None), ('max_features', 'sqrt'), ('min_samples_leaf', 3)]`
- 1/5 folds: `[('max_depth', 20), ('max_features', 0.1), ('min_samples_leaf', 1)]`

**Regressió logística**
- 2/5 folds: `[('logisticregression__C', 10)]`
- 1/5 folds: `[('logisticregression__C', 1)]`
- 1/5 folds: `[('logisticregression__C', 0.01)]`
- 1/5 folds: `[('logisticregression__C', 0.1)]`

**SVM-RBF**
- 3/5 folds: `[('svc__C', 10), ('svc__gamma', 0.0001)]`
- 2/5 folds: `[('svc__C', 100), ('svc__gamma', 0.0001)]`

## Ajust final amb tot train+validation (accuracy de CV OPTIMISTA, només per triar)

- Random Forest: `{'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1}` · CV=0.696
- Regressió logística: `{'logisticregression__C': 0.1}` · CV=0.736
- SVM-RBF: `{'svc__C': 100, 'svc__gamma': 0.0001}` · CV=0.724

Si els hiperparàmetres canvien molt entre folds, la superfície és plana i el «millor» és inestable. Cap model s'avalua al test.
