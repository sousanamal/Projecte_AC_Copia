# Anàlisi automàtica del sweep · Log-mel (40)

_Xifres calculades automàticament a partir del CSV. La interpretació va al README (decisions D3/D4)._

## Dades del sweep
- Configuracions: 80 · llavors per configuració: 3 · pistes a validation: 150
- **Millor configuració:** k=500, n_fft=512, solapament=50% → accuracy 0.711 ± 0.015 (std entre llavors), macro F1 0.707
- **Soroll de la validació:** error estàndard binomial ≈ 0.037 (≈3.7 punts). Diferències menors que ~7.4 punts no es poden distingir amb aquesta validació.
- Variabilitat entre llavors (std mitjana): 0.023
- **Baseline de W1** (k=10, finestra per defecte): 0.491 → millora de +22.0 punts (supera el soroll)

## Efecte de k (només varia k) · finestra fixa n_fft=2048, solapament=50%

| k | Accuracy | Macro F1 |
|---|---|---|
| 10 | 0.491 ± 0.028 | 0.484 |
| 50 | 0.593 ± 0.020 | 0.576 |
| 100 | 0.627 ± 0.020 | 0.615 |
| 200 | 0.644 ± 0.025 | 0.638 |
| 500 | 0.658 ± 0.019 | 0.650 |

- Millor k: **500**. A partir de **k=100** l'accuracy ja és indistingible del màxim (marge = 3.7 punts): augmentar k més no aporta millora demostrable.

## Efecte de la finestra (k=500 fix)

- Mida de finestra (solapament 50%): rang de 9.6 punts → supera el soroll. Millor n_fft = 512.
- Solapament (n_fft=2048): rang de 2.7 punts → dins del soroll. Millor solapament = 25%.

## Interacció k × finestra: millor k per finestra

| n_fft | Solapament | Millor k | Accuracy |
|---|---|---|---|
| 512 | 0% | 500 | 0.698 |
| 512 | 25% | 200 | 0.676 |
| 512 | 50% | 500 | 0.711 |
| 512 | 75% | 500 | 0.698 |
| 1024 | 0% | 200 | 0.669 |
| 1024 | 25% | 500 | 0.682 |
| 1024 | 50% | 500 | 0.696 |
| 1024 | 75% | 200 | 0.689 |
| 2048 | 0% | 500 | 0.662 |
| 2048 | 25% | 500 | 0.673 |
| 2048 | 50% | 500 | 0.658 |
| 2048 | 75% | 100 | 0.669 |
| 4096 | 0% | 200 | 0.602 |
| 4096 | 25% | 500 | 0.629 |
| 4096 | 50% | 500 | 0.616 |
| 4096 | 75% | 500 | 0.644 |

- Valors diferents de k òptim entre finestres: [100, 200, 500]. El k òptim depèn de la finestra.
