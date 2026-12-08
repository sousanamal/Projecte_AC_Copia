# Anàlisi automàtica A1 · imatge

_Xifres calculades automàticament; la interpretació va al README del Bloc A (D7)._

- Folds: 5 · validació = 1/5 de train+validation (≈85% de les pistes)
- **Millor configuració:** `columnes, k=1000` → 0.579 ± 0.048 (macro F1 0.573)
- **Millor baseline de columnes (W2):** `columnes, k=1000` → 0.579 ± 0.048
- Diferència aparellada millor − columnes: +0.0 punts (EE 0.0); millor en 0/5 folds → **dins del soroll**

## Millor configuració de cada mètode

| Mètode | Configuració | Accuracy (± std folds) | Macro F1 |
|---|---|---|---|
| columnes (W2) | `columnes, k=1000` | 0.579 ± 0.048 | 0.573 |
| patch (patrons 2D) | `patch, k=300, bandes=3` | 0.548 ± 0.046 | 0.532 |

## Efecte de les bandes de freqüència (mateix descriptor i k)

| Descriptor | k | bandes=1 | bandes>1 | diferència |
|---|---|---|---|---|
| patch | 100 | 0.511 | 0.499 (bandes=3) | -1.2 pts |
| patch | 300 | 0.542 | 0.548 (bandes=3) | +0.6 pts |
| patch | 1000 | 0.544 | 0.538 (bandes=3) | -0.6 pts |

## Precaucions

- La millor de moltes configuracions s'ha triat sobre els mateixos folds: lleuger optimisme (winner's curse).
- Si el millor `k` és el màxim provat, l'òptim pot ser més gran.
- Mireu `exemple_imatge.png`: si hi ha marges/eixos, reexecuteu amb `--crop` i compareu.
