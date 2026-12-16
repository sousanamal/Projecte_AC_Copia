# Classificador final · MFCC

- Característiques: MFCC; n_fft=1024; solapament=25%; hop=768; k=1000.
- Protocol: 5 folds estratificats sobre train+validation; 849 prediccions out-of-fold.
- **El test fixat no s'ha avaluat.** La selecció de paràmetres i de model fa servir els mateixos folds; per tant, la millor mitjana és lleugerament optimista.
- Criteri: dins de cada model, millor accuracy mitjana dels folds (desempats per macro-F1 i estabilitat); el model final és SVM-RBF (FINAL_MODEL).

## Graelles provades

- SVM-RBF: C = 1, 10, 100; gamma = f/k per f = 0.03, 0.1, 0.3, 1.
- Random Forest: 300 arbres; max_features = sqrt, 0.1, 0.3; min_samples_leaf = 1, 3, 5.
- Regressió logística: C = 0.001, 0.01, 0.1, 1, 10, 100.

## Comparació

| Classificador | Millors paràmetres | Accuracy ± std | mín–màx folds | Macro-F1 | Train−validation |
|---|---|---:|---:|---:|---:|
| Regressió logística | C=10 | 0.726 ± 0.041 | 0.688–0.788 | 0.724 | 0.274 |
| SVM-RBF | C=10, gamma_f=0.1 | 0.723 ± 0.029 | 0.676–0.747 | 0.722 | 0.253 |
| Random Forest | max_features=0.1, min_samples_leaf=1 | 0.687 ± 0.026 | 0.659–0.722 | 0.679 | 0.312 |

## Robustesa de la tria

Comparant els dos primers models en els mateixos folds, Δ accuracy (SVM-RBF − Regressió logística) = -0.0023 ± 0.0163 error estàndard; SVM-RBF guanya 2/5 folds. Si la diferència és dins del soroll (menys de 2 errors estàndard), els dos models són pràcticament empatats. SVM-RBF és el model final per decisió del projecte (FINAL_MODEL), no per una superioritat concloent.

## Millor model: SVM-RBF

- Paràmetres: C=10, gamma_f=0.1.
- Accuracy OOF: 0.715; macro-F1 OOF: 0.713.
- Top-2 / Top-3 segons probabilitats: 0.853 / 0.915.
- Confiança mitjana màxima: 0.529; encerts 0.545; errors 0.489.
- Calibratge: ECE (10 intervals) = 0.189; Brier multiclasse = 0.499. ECE i Brier més baixos són millors.
- Robustesa entre folds: accuracy 0.028 (mín 0.676, màx 0.753); macro-F1 std 0.031.
- Accuracy per fold: 0.676, 0.706, 0.753, 0.724, 0.716.

## Mètriques per gènere

| Gènere | Precisió | Recall | F1 | Suport |
|---|---:|---:|---:|---:|
| blues | 0.803 | 0.718 | 0.758 | 85 |
| classical | 0.886 | 0.918 | 0.902 | 85 |
| country | 0.714 | 0.706 | 0.710 | 85 |
| disco | 0.494 | 0.518 | 0.506 | 85 |
| hiphop | 0.686 | 0.694 | 0.690 | 85 |
| jazz | 0.838 | 0.738 | 0.785 | 84 |
| metal | 0.755 | 0.871 | 0.809 | 85 |
| pop | 0.750 | 0.847 | 0.796 | 85 |
| reggae | 0.633 | 0.671 | 0.651 | 85 |
| rock | 0.588 | 0.471 | 0.523 | 85 |

## Confusions més freqüents (real → predit)

| Gènere real | Confós amb | Casos | % dels errors |
|---|---|---:|---:|
| rock | disco | 13 | 5.4% |
| disco | rock | 12 | 5.0% |
| hiphop | reggae | 11 | 4.5% |
| reggae | hiphop | 10 | 4.1% |
| country | disco | 9 | 3.7% |
| disco | pop | 9 | 3.7% |
| jazz | classical | 8 | 3.3% |
| rock | metal | 8 | 3.3% |
| blues | metal | 7 | 2.9% |
| disco | hiphop | 6 | 2.5% |

Matriu de confusió i gràfic de fiabilitat: `matriu_confusio.csv` / `matriu_confusio.png` i `fiabilitat_confiança.png`.
