# Anàlisi automàtica del sweep · Imatge d'espectrograma (64)

_Xifres calculades automàticament a partir del CSV. La interpretació va al README (decisions D3/D4)._

## Dades del sweep
- Configuracions: 5 · llavors per configuració: 3 · pistes a validation: 150
- **Millor configuració:** k=50 → accuracy 0.591 ± 0.023 (std entre llavors), macro F1 0.590
- **Soroll de la validació:** error estàndard binomial ≈ 0.040 (≈4.0 punts). Diferències menors que ~8.0 punts no es poden distingir amb aquesta validació.
- Variabilitat entre llavors (std mitjana): 0.024
- **Baseline de W1** (k=10, finestra per defecte): 0.427 → millora de +16.4 punts (supera el soroll)

## Efecte de k (només varia k)

| k | Accuracy | Macro F1 |
|---|---|---|
| 10 | 0.427 ± 0.018 | 0.425 |
| 50 | 0.591 ± 0.023 | 0.590 |
| 100 | 0.589 ± 0.017 | 0.589 |
| 200 | 0.589 ± 0.028 | 0.590 |
| 500 | 0.578 ± 0.037 | 0.577 |

- Millor k: **50**. A partir de **k=50** l'accuracy ja és indistingible del màxim (marge = 4.0 punts): augmentar k més no aporta millora demostrable.
