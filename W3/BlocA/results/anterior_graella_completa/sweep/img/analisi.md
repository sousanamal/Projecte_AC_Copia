# Anàlisi automàtica de l'escombrat · Imatge · SIFT dens (128)

_Xifres calculades automàticament a partir del CSV. La interpretació va al README (decisions D7-D10)._

## Dades de l'escombrat
- Configuracions: 6 · folds per configuració: 5 · pistes avaluades en total: 849
- **Millor configuració:** k=500 → accuracy 0.570 ± 0.040 (std entre folds), macro F1 0.560
- **Soroll de l'estimació:** error estàndard binomial ≈ 0.017 (≈1.7 punts) amb 849 pistes. Diferències menors que ~3.4 punts no es poden distingir.
- **Vora de la graella:** no (òptim a l'interior).

## Efecte de k (només varia k)

| k | Accuracy | Macro F1 |
|---|---|---|
| 50 | 0.505 ± 0.034 | 0.491 |
| 100 | 0.515 ± 0.023 | 0.504 |
| 200 | 0.550 ± 0.050 | 0.544 |
| 300 | 0.565 ± 0.016 | 0.557 |
| 500 | 0.570 ± 0.040 | 0.560 |
| 1000 | 0.569 ± 0.039 | 0.561 |

- Millor k: **500**. A partir de **k=300** l'accuracy ja és indistingible del màxim (marge = 1.7 punts).
