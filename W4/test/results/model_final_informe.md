# Avaluació del model final W4 · SVM-RBF

- Configuració: MFCC, n_fft=1024, solapament=25%, k=1000; SVM C=10.0, gamma=0.0001.
- L'artefacte entrenat sobre train+validation s'ha carregat; aquest script no ajusta cap transformació ni classificador.
- El test GTZAN s'ha avaluat una sola vegada. FMA és una comparació externa OOD, no forma part del test GTZAN ni de la selecció.

## Comparació

| Escenari | n | Accuracy | Macro-F1 | Error estàndard accuracy |
|---|---:|---:|---:|---:|
| CV OOF GTZAN | 849 | 0.723 | 0.722 | std folds 0.029 |
| Test GTZAN | 150 | 0.727 | 0.727 | ±0.036 |
| FMA OOD (mostra 300) | 300 | 0.303 | 0.375 | ±0.027 |

FMA és una mostra equilibrada de 100 pistes per gènere (hiphop, pop, rock); no té les deu classes de GTZAN, així que el seu macro-F1 es calcula sobre aquestes tres classes reals. Les prediccions a les altres set classes de GTZAN compten com errors de recall.

## Mètriques per gènere · test GTZAN

| Gènere | Precision | Recall | F1 | Suport |
|---|---:|---:|---:|---:|
| blues | 0.562 | 0.600 | 0.581 | 15 |
| classical | 0.933 | 0.933 | 0.933 | 15 |
| country | 0.769 | 0.667 | 0.714 | 15 |
| disco | 0.538 | 0.467 | 0.500 | 15 |
| hiphop | 0.632 | 0.800 | 0.706 | 15 |
| jazz | 0.867 | 0.867 | 0.867 | 15 |
| metal | 1.000 | 0.800 | 0.889 | 15 |
| pop | 0.750 | 0.800 | 0.774 | 15 |
| reggae | 0.647 | 0.733 | 0.688 | 15 |
| rock | 0.643 | 0.600 | 0.621 | 15 |

## Confiança i errors · test GTZAN

- Confiança mitjana quan encerta: 0.777.
- Confiança mitjana quan falla: 0.527.
- Top-1 / Top-2 / Top-3: 0.727 / 0.880 / 0.933.

## Parelles de gèneres més confoses · test GTZAN

- disco → hiphop: 4 pistes.
- rock → reggae: 3 pistes.
- country → blues: 3 pistes.
- reggae → hiphop: 2 pistes.
- pop → disco: 2 pistes.

Figures: `figures/model_final_01_comparacio_escenaris.png`, `model_final_02_matrius_confusio.png`, `model_final_03_metriques_per_genere.png` i `model_final_04_confianca_topk.png`.
