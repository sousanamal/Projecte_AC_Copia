# Avaluació del model final W4 · SVM-RBF

- Configuració: MFCC, n_fft=1024, solapament=25%, k=1000; SVM C=100.0, gamma=3e-05.
- L'artefacte entrenat sobre train+validation s'ha carregat; aquest script no ajusta cap transformació ni classificador.
- Aquest bundle s'ha avaluat una vegada. FMA és una comparació externa OOD, no forma part del test GTZAN ni de la selecció.

## Comparació

| Escenari | n | Accuracy | Macro-F1 | Error estàndard accuracy |
|---|---:|---:|---:|---:|
| CV OOF GTZAN | 849 | 0.729 | 0.729 | std folds 0.016 |
| Test GTZAN | 150 | 0.700 | 0.704 | ±0.037 |
| FMA OOD (mostra 300) | 300 | 0.280 | 0.358 | ±0.026 |

FMA és una mostra equilibrada de 100 pistes per gènere (hiphop, pop, rock); no té les deu classes de GTZAN, així que el seu macro-F1 es calcula sobre aquestes tres classes reals. Les prediccions a les altres set classes de GTZAN compten com errors de recall.

## Mètriques per gènere · test GTZAN

| Gènere | Precision | Recall | F1 | Suport |
|---|---:|---:|---:|---:|
| blues | 0.611 | 0.733 | 0.667 | 15 |
| classical | 1.000 | 0.933 | 0.966 | 15 |
| country | 0.769 | 0.667 | 0.714 | 15 |
| disco | 0.583 | 0.467 | 0.519 | 15 |
| hiphop | 0.500 | 0.667 | 0.571 | 15 |
| jazz | 0.867 | 0.867 | 0.867 | 15 |
| metal | 1.000 | 0.733 | 0.846 | 15 |
| pop | 0.714 | 0.667 | 0.690 | 15 |
| reggae | 0.556 | 0.667 | 0.606 | 15 |
| rock | 0.600 | 0.600 | 0.600 | 15 |

## Confiança i errors · test GTZAN

- Confiança mitjana quan encerta: 0.773.
- Confiança mitjana quan falla: 0.526.
- Top-1 / Top-2 / Top-3: 0.713 / 0.860 / 0.940.

## Parelles de gèneres més confoses · test GTZAN

- disco → hiphop: 4 pistes.
- reggae → hiphop: 3 pistes.
- country → blues: 3 pistes.
- rock → reggae: 2 pistes.
- rock → hiphop: 2 pistes.

Figures: `figures/model_final_01_comparacio_escenaris.png`, `model_final_02_matrius_confusio.png`, `model_final_03_metriques_per_genere.png` i `model_final_04_confianca_topk.png`.
