# Anàlisi automàtica del sweep · MFCC (20)

_Xifres calculades automàticament a partir del CSV. La interpretació va al README (decisions D3/D4)._

## Dades del sweep
- Configuracions: 80 · llavors per configuració: 3 · pistes a validation: 150
- **Millor configuració:** k=500, n_fft=512, solapament=50% → accuracy 0.718 ± 0.019 (std entre llavors), macro F1 0.714
- **Soroll de la validació:** error estàndard binomial ≈ 0.037 (≈3.7 punts). Diferències menors que ~7.3 punts no es poden distingir amb aquesta validació.
- Variabilitat entre llavors (std mitjana): 0.022
- **Baseline de W1** (k=10, finestra per defecte): 0.507 → millora de +21.1 punts (supera el soroll)

## Efecte de k (només varia k) · finestra fixa n_fft=2048, solapament=50%

| k | Accuracy | Macro F1 |
|---|---|---|
| 10 | 0.507 ± 0.044 | 0.496 |
| 50 | 0.627 ± 0.000 | 0.622 |
| 100 | 0.676 ± 0.010 | 0.670 |
| 200 | 0.651 ± 0.021 | 0.646 |
| 500 | 0.680 ± 0.012 | 0.674 |

- Millor k: **500**. A partir de **k=100** l'accuracy ja és indistingible del màxim (marge = 3.7 punts): augmentar k més no aporta millora demostrable.

## Efecte de la finestra (k=500 fix)

- Mida de finestra (solapament 50%): rang de 3.8 punts → dins del soroll. Millor n_fft = 512.
- Solapament (n_fft=2048): rang de 2.0 punts → dins del soroll. Millor solapament = 75%.

## Interacció k × finestra: millor k per finestra

| n_fft | Solapament | Millor k | Accuracy |
|---|---|---|---|
| 512 | 0% | 500 | 0.707 |
| 512 | 25% | 500 | 0.704 |
| 512 | 50% | 500 | 0.718 |
| 512 | 75% | 500 | 0.700 |
| 1024 | 0% | 500 | 0.700 |
| 1024 | 25% | 500 | 0.704 |
| 1024 | 50% | 500 | 0.707 |
| 1024 | 75% | 500 | 0.711 |
| 2048 | 0% | 500 | 0.689 |
| 2048 | 25% | 200 | 0.684 |
| 2048 | 50% | 500 | 0.680 |
| 2048 | 75% | 500 | 0.696 |
| 4096 | 0% | 200 | 0.689 |
| 4096 | 25% | 500 | 0.671 |
| 4096 | 50% | 500 | 0.687 |
| 4096 | 75% | 500 | 0.689 |

- Valors diferents de k òptim entre finestres: [200, 500]. El k òptim depèn de la finestra.
