# Anàlisi automàtica A4 · classificadors

_Xifres calculades automàticament; la interpretació va al README del Bloc A (D10)._

- Configuració: n_fft=512, solapament 50%, k=1000 (millor de l'escombrat A2 (K-fold)) · dimensió de l'histograma d=1000
- K-fold exterior = 5 · cerca interior = 3 folds (imbricat: l'accuracy «tuned» no és optimista per la cerca)

| Model | Variant | Accuracy (± std folds) | Macro F1 | Accuracy train | Diferència train−val |
|---|---|---|---|---|---|
| Regressió logística | tuned | 0.767 ± 0.032 | 0.766 | 0.999 | 0.232 |
| SVM-RBF | tuned | 0.762 ± 0.040 | 0.762 | 0.989 | 0.227 |
| Regressió logística | default | 0.740 ± 0.040 | 0.739 | 0.999 | 0.259 |
| SVM-RBF | default | 0.707 ± 0.022 | 0.703 | 0.999 | 0.292 |
| Random Forest | tuned | 0.695 ± 0.028 | 0.691 | 0.999 | 0.304 |
| Random Forest | default | 0.686 ± 0.020 | 0.678 | 0.999 | 0.314 |

## Millora de l'ajust (tuned − default, aparellat per folds)

| Model | Δ (pts) | EE | tuned millor en | veredicte |
|---|---|---|---|---|
| Random Forest | +0.9 | 0.7 | 3/5 folds | dins del soroll |
| Regressió logística | +2.7 | 0.7 | 5/5 folds | supera el soroll |
| SVM-RBF | +5.5 | 1.8 | 5/5 folds | supera el soroll |

## Comparació entre models ajustats (aparellada)

| A − B | Δ (pts) | EE | A millor en | veredicte |
|---|---|---|---|---|
| Random Forest − Regressió logística | -7.2 | 0.9 | 0/5 | supera el soroll |
| Random Forest − SVM-RBF | -6.7 | 1.0 | 0/5 | supera el soroll |
| Regressió logística − SVM-RBF | +0.5 | 0.5 | 2/5 | dins del soroll |

## Hiperparàmetres triats a cada fold (cerca interior)

**Random Forest**
- 2/5 folds: `{"max_depth": 20, "max_features": 0.1, "min_samples_leaf": 1, "n_estimators": 300}`
- 1/5 folds: `{"max_depth": 20, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300}`
- 1/5 folds: `{"max_depth": null, "max_features": 0.1, "min_samples_leaf": 1, "n_estimators": 300}`
- 1/5 folds: `{"max_depth": 20, "max_features": 0.3, "min_samples_leaf": 1, "n_estimators": 300}`

**Regressió logística**
- 2/5 folds: `{"clf__C": 1, "pre": "hellinger+std"}`
- 2/5 folds: `{"clf__C": 0.1, "pre": "hellinger+std"}`
- 1/5 folds: `{"clf__C": 10, "pre": "hellinger+std"}`

**SVM-RBF**
- 2/5 folds: `{"clf__C": 100, "clf__gamma": 0.0003, "pre": "hellinger+std"}`
- 2/5 folds: `{"clf__C": 10, "clf__gamma": 0.0003, "pre": "hellinger+std"}`
- 1/5 folds: `{"clf__C": 10, "clf__gamma": 0.0001, "pre": "hellinger+std"}`

## Ajust final sobre tot train+validation (K-fold de 5; accuracy OPTIMISTA, només per triar)

- Random Forest: `{"max_depth": 20, "max_features": 0.1, "min_samples_leaf": 1, "n_estimators": 300}` · CV=0.688
- Regressió logística: `{"clf__C": 0.1, "pre": "hellinger+std"}` · CV=0.770
- SVM-RBF: `{"clf__C": 10, "clf__gamma": 0.0003, "pre": "hellinger+std"}` · CV=0.770

## Precaucions

- Si els hiperparàmetres triats canvien molt entre folds, la superfície és plana: el «millor» és inestable.
- Un gap train−val gran (≈0.25-0.30 a W2) indica sobreajust; mireu si l'ajust l'ha reduït.
- Cap classificador s'avalua al test.
