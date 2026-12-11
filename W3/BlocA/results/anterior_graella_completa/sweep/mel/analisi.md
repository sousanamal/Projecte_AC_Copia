# Anàlisi automàtica de l'escombrat · Log-mel (40)

_Xifres calculades automàticament a partir del CSV. La interpretació va al README (decisions D7-D10)._

## Dades de l'escombrat
- Configuracions: 28 · folds per configuració: 5 · pistes avaluades en total: 849
- **Millor configuració:** k=1000, n_fft=1024, solapament=75% → accuracy 0.667 ± 0.048 (std entre folds), macro F1 0.657
- **Soroll de l'estimació:** error estàndard binomial ≈ 0.016 (≈1.6 punts) amb 849 pistes. Diferències menors que ~3.2 punts no es poden distingir.
- **Vora de la graella:** no (òptim a l'interior).

## Efecte de k (només varia k) · finestra fixa n_fft=512, solapament=50%

| k | Accuracy | Macro F1 |
|---|---|---|
| 100 | 0.607 ± 0.023 | 0.596 |
| 200 | 0.653 ± 0.045 | 0.647 |
| 300 | 0.635 ± 0.005 | 0.627 |
| 500 | 0.664 ± 0.028 | 0.657 |
| 1000 | 0.649 ± 0.019 | 0.642 |
| 2000 | 0.657 ± 0.041 | 0.648 |

- Millor k: **500**. A partir de **k=200** l'accuracy ja és indistingible del màxim (marge = 1.6 punts).

## Efecte de la finestra (k=500 fix)

- Mida de finestra (solapament 50%): rang de 1.5 punts → dins del soroll. Millor n_fft = 512.
- Solapament (n_fft=512): rang de 1.4 punts → dins del soroll. Millor solapament = 50%.

## Interacció k × finestra: millor k per finestra

| n_fft | Solapament | hop | Millor k | Accuracy |
|---|---|---|---|---|
| 256 | 50% | 128 | 1000 | 0.660 |
| 256 | 75% | 64 | 1000 | 0.661 |
| 512 | 50% | 256 | 500 | 0.664 |
| 512 | 75% | 128 | 1000 | 0.665 |
| 1024 | 50% | 512 | 2000 | 0.657 |
| 1024 | 75% | 256 | 1000 | 0.667 |

## Control de hop (k=1000): mateix hop = mateix nombre de frames

| hop | n_fft | Solapament | Accuracy |
|---|---|---|---|
| 128 | 256 | 50% | 0.660 |
| 128 | 512 | 75% | 0.665 |
| 256 | 512 | 50% | 0.649 |
| 256 | 1024 | 75% | 0.667 |

- Si finestres diferents amb el MATEIX hop rendeixen igual, l'efecte de W2 era el nombre de frames, no la mida de finestra.
