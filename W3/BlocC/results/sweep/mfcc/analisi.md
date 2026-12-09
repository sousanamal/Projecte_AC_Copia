# Anàlisi automàtica de l'escombrat · MFCC (20)

_Xifres calculades automàticament a partir del CSV. La interpretació va al README (decisions D7-D10)._

## Dades de l'escombrat
- Configuracions: 24 · folds per configuració: 5 · pistes avaluades en total: 2547
- **Millor configuració:** k=2000, n_fft=512, solapament=75% → accuracy 0.682 ± 0.034 (std entre folds), macro F1 0.680
- **Soroll de l'estimació:** error estàndard binomial ≈ 0.009 (≈0.9 punts) amb 2547 pistes. Diferències menors que ~1.8 punts no es poden distingir.
- **Vora de la graella:** k és el màxim de la graella → l'òptim pot ser fora del rang provat.

## Efecte de k (només varia k) · finestra fixa n_fft=512, solapament=50%

| k | Accuracy | Macro F1 |
|---|---|---|
| 200 | 0.670 ± 0.028 | 0.669 |
| 500 | 0.671 ± 0.033 | 0.669 |
| 1000 | 0.678 ± 0.032 | 0.675 |
| 2000 | 0.674 ± 0.036 | 0.671 |

- Millor k: **1000**. A partir de **k=200** l'accuracy ja és indistingible del màxim (marge = 0.9 punts).

## Efecte de la finestra (k=1000 fix)

- Mida de finestra (solapament 50%): rang de 1.7 punts → dins del soroll. Millor n_fft = 512.
- Solapament (n_fft=512): rang de 0.2 punts → dins del soroll. Millor solapament = 50%.

## Interacció k × finestra: millor k per finestra

| n_fft | Solapament | hop | Millor k | Accuracy |
|---|---|---|---|---|
| 256 | 50% | 128 | 2000 | 0.667 |
| 256 | 75% | 64 | 2000 | 0.673 |
| 512 | 50% | 256 | 1000 | 0.678 |
| 512 | 75% | 128 | 2000 | 0.682 |
| 1024 | 50% | 512 | 2000 | 0.679 |
| 1024 | 75% | 256 | 200 | 0.676 |

## Control de hop (k=2000): mateix hop = mateix nombre de frames

| hop | n_fft | Solapament | Accuracy |
|---|---|---|---|
| 128 | 256 | 50% | 0.667 |
| 128 | 512 | 75% | 0.682 |
| 256 | 512 | 50% | 0.674 |
| 256 | 1024 | 75% | 0.676 |

- Si finestres diferents amb el MATEIX hop rendeixen igual, l'efecte de W2 era el nombre de frames, no la mida de finestra.
