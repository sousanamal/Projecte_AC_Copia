# Anàlisi automàtica de l'escombrat · Log-mel (40)

_Xifres calculades automàticament a partir del CSV. La interpretació va al README (decisions D7-D10)._

## Dades de l'escombrat
- Configuracions: 24 · folds per configuració: 5 · pistes avaluades en total: 2547
- **Millor configuració:** k=2000, n_fft=1024, solapament=75% → accuracy 0.656 ± 0.026 (std entre folds), macro F1 0.654
- **Soroll de l'estimació:** error estàndard binomial ≈ 0.009 (≈0.9 punts) amb 2547 pistes. Diferències menors que ~1.9 punts no es poden distingir.
- **Vora de la graella:** k és el màxim de la graella → l'òptim pot ser fora del rang provat.

## Efecte de k (només varia k) · finestra fixa n_fft=512, solapament=50%

| k | Accuracy | Macro F1 |
|---|---|---|
| 200 | 0.645 ± 0.033 | 0.644 |
| 500 | 0.655 ± 0.031 | 0.652 |
| 1000 | 0.652 ± 0.036 | 0.651 |
| 2000 | 0.651 ± 0.025 | 0.648 |

- Millor k: **500**. A partir de **k=500** l'accuracy ja és indistingible del màxim (marge = 0.9 punts).

## Efecte de la finestra (k=500 fix)

- Mida de finestra (solapament 50%): rang de 1.6 punts → dins del soroll. Millor n_fft = 1024.
- Solapament (n_fft=512): rang de 0.5 punts → dins del soroll. Millor solapament = 50%.

## Interacció k × finestra: millor k per finestra

| n_fft | Solapament | hop | Millor k | Accuracy |
|---|---|---|---|---|
| 256 | 50% | 128 | 1000 | 0.650 |
| 256 | 75% | 64 | 2000 | 0.649 |
| 512 | 50% | 256 | 500 | 0.655 |
| 512 | 75% | 128 | 1000 | 0.650 |
| 1024 | 50% | 512 | 500 | 0.655 |
| 1024 | 75% | 256 | 2000 | 0.656 |

## Control de hop (k=2000): mateix hop = mateix nombre de frames

| hop | n_fft | Solapament | Accuracy |
|---|---|---|---|
| 128 | 256 | 50% | 0.648 |
| 128 | 512 | 75% | 0.647 |
| 256 | 512 | 50% | 0.651 |
| 256 | 1024 | 75% | 0.656 |

- Si finestres diferents amb el MATEIX hop rendeixen igual, l'efecte de W2 era el nombre de frames, no la mida de finestra.
