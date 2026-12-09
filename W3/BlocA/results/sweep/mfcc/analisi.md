# Anàlisi automàtica de l'escombrat · MFCC (20)

_Xifres calculades automàticament a partir del CSV. La interpretació va al README (decisions D7-D10)._

## Dades de l'escombrat
- Configuracions: 28 · folds per configuració: 5 · pistes avaluades en total: 849
- **Millor configuració:** k=1000, n_fft=256, solapament=50% → accuracy 0.695 ± 0.038 (std entre folds), macro F1 0.688
- **Soroll de l'estimació:** error estàndard binomial ≈ 0.016 (≈1.6 punts) amb 849 pistes. Diferències menors que ~3.2 punts no es poden distingir.
- **Vora de la graella:** n_fft és el mínim de la graella → l'òptim pot ser fora del rang provat.

## Efecte de k (només varia k) · finestra fixa n_fft=512, solapament=50%

| k | Accuracy | Macro F1 |
|---|---|---|
| 100 | 0.627 ± 0.027 | 0.623 |
| 200 | 0.648 ± 0.022 | 0.642 |
| 300 | 0.643 ± 0.016 | 0.637 |
| 500 | 0.675 ± 0.040 | 0.670 |
| 1000 | 0.675 ± 0.030 | 0.667 |
| 2000 | 0.685 ± 0.039 | 0.678 |

- Millor k: **2000**. A partir de **k=500** l'accuracy ja és indistingible del màxim (marge = 1.6 punts).

## Efecte de la finestra (k=2000 fix)

- Mida de finestra (solapament 50%): rang de 2.1 punts → dins del soroll. Millor n_fft = 512.
- Solapament (n_fft=512): rang de 0.7 punts → dins del soroll. Millor solapament = 75%.

## Interacció k × finestra: millor k per finestra

| n_fft | Solapament | hop | Millor k | Accuracy |
|---|---|---|---|---|
| 256 | 50% | 128 | 1000 | 0.695 |
| 256 | 75% | 64 | 2000 | 0.684 |
| 512 | 50% | 256 | 2000 | 0.685 |
| 512 | 75% | 128 | 2000 | 0.693 |
| 1024 | 50% | 512 | 200 | 0.668 |
| 1024 | 75% | 256 | 500 | 0.682 |

## Control de hop (k=1000): mateix hop = mateix nombre de frames

| hop | n_fft | Solapament | Accuracy |
|---|---|---|---|
| 128 | 256 | 50% | 0.695 |
| 128 | 512 | 75% | 0.687 |
| 256 | 512 | 50% | 0.675 |
| 256 | 1024 | 75% | 0.675 |

- Si finestres diferents amb el MATEIX hop rendeixen igual, l'efecte de W2 era el nombre de frames, no la mida de finestra.
