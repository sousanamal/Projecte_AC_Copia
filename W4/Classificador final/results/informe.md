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
| Regressió logística | C=0.1 | 0.729 ± 0.020 | 0.712–0.759 | 0.727 | 0.270 |
| SVM-RBF | C=100, gamma_f=0.03 | 0.729 ± 0.016 | 0.712–0.753 | 0.729 | 0.270 |
| Random Forest | max_features=0.1, min_samples_leaf=1 | 0.690 ± 0.016 | 0.671–0.712 | 0.684 | 0.309 |

## Robustesa de la tria

Comparant els dos primers models en els mateixos folds, Δ accuracy (SVM-RBF − Regressió logística) = -0.0000 ± 0.0067 error estàndard; SVM-RBF guanya 1/5 folds. Si la diferència és dins del soroll (menys de 2 errors estàndard), els dos models són pràcticament empatats. SVM-RBF és el model final per decisió del projecte (FINAL_MODEL), no per una superioritat concloent.

## Millor model: SVM-RBF

- Paràmetres: C=100, gamma_f=0.03.
- Accuracy OOF: 0.726; macro-F1 OOF: 0.723.
- Top-2 / Top-3 segons probabilitats: 0.846 / 0.913.
- Confiança mitjana màxima: 0.539; encerts 0.556; errors 0.495.
- Calibratge: ECE (10 intervals) = 0.190; Brier multiclasse = 0.487. ECE i Brier més baixos són millors.
- Robustesa entre folds: accuracy 0.014 (mín 0.706, màx 0.741); macro-F1 std 0.012.
- Accuracy per fold: 0.741, 0.706, 0.718, 0.735, 0.728.

## Mètriques per gènere

| Gènere | Precisió | Recall | F1 | Suport |
|---|---:|---:|---:|---:|
| blues | 0.848 | 0.788 | 0.817 | 85 |
| classical | 0.919 | 0.941 | 0.930 | 85 |
| country | 0.674 | 0.706 | 0.690 | 85 |
| disco | 0.586 | 0.600 | 0.593 | 85 |
| hiphop | 0.633 | 0.671 | 0.651 | 85 |
| jazz | 0.868 | 0.786 | 0.825 | 84 |
| metal | 0.774 | 0.847 | 0.809 | 85 |
| pop | 0.767 | 0.812 | 0.789 | 85 |
| reggae | 0.611 | 0.682 | 0.644 | 85 |
| rock | 0.571 | 0.423 | 0.486 | 85 |

## Confusions més freqüents (real → predit)

| Gènere real | Confós amb | Casos | % dels errors |
|---|---|---:|---:|
| hiphop | reggae | 14 | 6.0% |
| rock | disco | 14 | 6.0% |
| rock | country | 11 | 4.7% |
| reggae | hiphop | 10 | 4.3% |
| disco | hiphop | 8 | 3.4% |
| blues | metal | 7 | 3.0% |
| country | disco | 6 | 2.6% |
| country | pop | 6 | 2.6% |
| disco | country | 6 | 2.6% |
| disco | rock | 6 | 2.6% |

Matriu de confusió i gràfic de fiabilitat: `matriu_confusio.csv` / `matriu_confusio.png` i `fiabilitat_confiança.png`.
