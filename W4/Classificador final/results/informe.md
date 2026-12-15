# Classificador final · MFCC

- Característiques: MFCC; n_fft=1024; solapament=25%; hop=768; k=1000.
- Protocol: 5 folds estratificats sobre train+validation; 849 prediccions out-of-fold.
- **El test fixat no s'ha avaluat.** La selecció de paràmetres i de model fa servir els mateixos folds; per tant, la millor mitjana és lleugerament optimista.
- Criteri de selecció: millor accuracy mitjana dels folds; desempats per macro-F1 i estabilitat.

## Graelles provades

- SVM-RBF: C = 1, 10, 100; gamma = f/k per f = 0.03, 0.1, 0.3, 1.
- Random Forest: 300 arbres; max_features = sqrt, 0.1, 0.3; min_samples_leaf = 1, 3, 5.
- Regressió logística: C = 0.001, 0.01, 0.1, 1, 10, 100.

## Comparació

| Classificador | Millors paràmetres | Accuracy ± std | mín–màx folds | Macro-F1 | Train−validation |
|---|---|---:|---:|---:|---:|
| Regressió logística | C=0.1 | 0.729 ± 0.020 | 0.712–0.759 | 0.727 | 0.270 |
| SVM-RBF | C=100, gamma_f=0.03 | 0.729 ± 0.016 | 0.712–0.753 | 0.729 | 0.270 |
| Random Forest | max_features=0.1, min_samples_leaf=1 | 0.690 ± 0.016 | 0.671–0.712 | 0.684 | 0.309 |

## Robustesa de la tria

Comparant regressió logística i SVM-RBF en els mateixos folds, Δ accuracy
(logística − SVM) = +0.0000 ± 0.0067 d'error estàndard; la logística guanya
2/5 folds. La diferència és dins del soroll: són pràcticament empatats. La
logística queda seleccionada per una accuracy mitjana minúsculament superior,
no per una superioritat concloent; SVM-RBF té macro-F1 lleugerament més alt.

## Millor model: Regressió logística

- Paràmetres: C=0.1.
- Accuracy OOF: 0.729; macro-F1 OOF: 0.731.
- Top-2 / Top-3 segons probabilitats: 0.841 / 0.914.
- Confiança mitjana màxima: 0.770; encerts 0.842; errors 0.577.
- Calibratge: ECE (10 intervals) = 0.044; Brier multiclasse = 0.377. ECE i Brier més baixos són millors.
- Robustesa entre folds: accuracy 0.020 (mín 0.712, màx 0.759); macro-F1 std 0.020.
- Accuracy per fold: 0.712, 0.724, 0.712, 0.759, 0.740.

## Mètriques per gènere

| Gènere | Precisió | Recall | F1 | Suport |
|---|---:|---:|---:|---:|
| blues | 0.827 | 0.729 | 0.775 | 85 |
| classical | 0.930 | 0.941 | 0.936 | 85 |
| country | 0.723 | 0.706 | 0.714 | 85 |
| disco | 0.549 | 0.588 | 0.568 | 85 |
| hiphop | 0.671 | 0.647 | 0.659 | 85 |
| jazz | 0.844 | 0.774 | 0.807 | 84 |
| metal | 0.847 | 0.847 | 0.847 | 85 |
| pop | 0.814 | 0.824 | 0.819 | 85 |
| reggae | 0.619 | 0.706 | 0.659 | 85 |
| rock | 0.517 | 0.529 | 0.523 | 85 |

## Confusions més freqüents (real → predit)

| Gènere real | Confós amb | Casos | % dels errors |
|---|---|---:|---:|
| hiphop | reggae | 14 | 6.1% |
| rock | disco | 12 | 5.2% |
| disco | rock | 11 | 4.8% |
| country | disco | 8 | 3.5% |
| hiphop | disco | 8 | 3.5% |
| blues | rock | 7 | 3.0% |
| disco | hiphop | 7 | 3.0% |
| reggae | hiphop | 7 | 3.0% |
| blues | metal | 6 | 2.6% |
| rock | country | 6 | 2.6% |

Matriu de confusió i gràfic de fiabilitat: `matriu_confusio.csv` / `matriu_confusio.png` i `fiabilitat_confiança.png`.
