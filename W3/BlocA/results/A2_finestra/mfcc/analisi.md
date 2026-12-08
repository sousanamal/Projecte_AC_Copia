# Anàlisi automàtica A2 · finestra i k (mfcc)

_Xifres calculades automàticament; la interpretació va al README del Bloc A (D8)._

- Configuracions: 24 · folds per configuració: 5
- **Millor:** k=1000, n_fft=512, solapament 50% (hop 256) → 0.686 ± 0.020, macro F1 0.678
- **Vora de la graella:** no (òptim a l'interior).

## Top 10 (mitjana ± std entre folds) i diferència aparellada respecte la millor

| # | n_fft | solap. | hop | k | frames/pista | Accuracy | Δ vs millor (pts, EE) | veredicte |
|---|---|---|---|---|---|---|---|---|
| 1 | 512 | 50% | 256 | 1000 | 2584 | 0.686 ± 0.020 | — | — |
| 2 | 256 | 75% | 64 | 1000 | 10336 | 0.684 ± 0.040 | -0.1 (1.8) | dins del soroll |
| 3 | 256 | 75% | 64 | 2000 | 10336 | 0.684 ± 0.018 | -0.1 (0.4) | dins del soroll |
| 4 | 512 | 75% | 128 | 2000 | 5168 | 0.683 ± 0.019 | -0.2 (0.9) | dins del soroll |
| 5 | 256 | 50% | 128 | 1000 | 5168 | 0.681 ± 0.030 | -0.5 (0.9) | dins del soroll |
| 6 | 256 | 75% | 64 | 500 | 10336 | 0.681 ± 0.016 | -0.5 (0.9) | dins del soroll |
| 7 | 1024 | 75% | 256 | 2000 | 2584 | 0.677 ± 0.046 | -0.8 (2.0) | dins del soroll |
| 8 | 1024 | 75% | 256 | 500 | 2584 | 0.674 ± 0.023 | -1.2 (1.2) | dins del soroll |
| 9 | 512 | 75% | 128 | 500 | 5168 | 0.674 ± 0.047 | -1.2 (1.6) | dins del soroll |
| 10 | 1024 | 50% | 512 | 1000 | 1292 | 0.673 ± 0.019 | -1.3 (1.1) | dins del soroll |

## Efecte de k (millor finestra: n_fft=512, solapament 50%)

| k | Accuracy | Macro F1 |
|---|---|---|
| 200 | 0.645 ± 0.023 | 0.641 |
| 500 | 0.671 ± 0.039 | 0.666 |
| 1000 | 0.686 ± 0.020 | 0.678 |
| 2000 | 0.673 ± 0.029 | 0.665 |

## Efecte de la finestra a k=1000 fix

| n_fft | solapament | hop | frames/pista | Accuracy |
|---|---|---|---|---|
| 256 | 50% | 128 | 5168 | 0.681 ± 0.030 |
| 256 | 75% | 64 | 10336 | 0.684 ± 0.040 |
| 512 | 50% | 256 | 2584 | 0.686 ± 0.020 |
| 512 | 75% | 128 | 5168 | 0.671 ± 0.037 |
| 1024 | 50% | 512 | 1292 | 0.673 ± 0.019 |
| 1024 | 75% | 256 | 2584 | 0.667 ± 0.028 |

## Control de hop (k=1000): mateix hop, finestra diferent

Si dues finestres amb el MATEIX hop (mateix nombre de frames) rendeixen igual, l'efecte de W2 era el nombre de frames, no la mida de finestra.

| hop | finestra (n_fft, solap.) | Accuracy |
|---|---|---|
| 128 | (256, 50%) | 0.681 ± 0.030 |
| 128 | (512, 75%) | 0.671 ± 0.037 |
| 256 | (512, 50%) | 0.686 ± 0.020 |
| 256 | (1024, 75%) | 0.667 ± 0.028 |

## Precaucions

- Els folds NO són independents (comparteixen pistes d'entrenament): «supera el soroll» és orientatiu.
- Triar la millor de N configuracions amb els mateixos folds infla lleugerament el resultat; les configuracions dins d'1-2 EE són indistingibles.
- n_fft=256 → només 129 bins: s'usen 64 bandes mel (a 512 i 1024, 128). És un canvi de preprocessament, no només de finestra.
- `top_configs.csv` (10 millors) és l'entrada del Bloc C.
