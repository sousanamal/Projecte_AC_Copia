# Escombrat · etapa 1 · Imatge · SIFT dens (128)

_Xifres calculades automàticament. La interpretació va al README (D8)._

- Què varia: **paràmetres del SIFT dens (step × size)**; k fixa = **1000**; Random Forest (200 arbres).
- **Sense K-fold:** diccionari i classificador entrenats amb el train; accuracy mesurada a validation (150 pistes). Test no tocat.
- Configuracions provades: 12. **Millor:** step=8, size=8 → accuracy **0.647** (EE binomial ±0.039), macro F1 0.643.
- Soroll: amb 150 pistes, l'error estàndard és ≈ 3.9 punts. «Indistingible» vol dir |Δ| < 2·EE(Δ) (EE(Δ) = sqrt(EE_a² + EE_b²), orientatiu).
- Passen a l'etapa 2 les **5** primeres. Indistingibles del millor: 6 de 12.

| # | Configuració | Accuracy val (± EE) | Macro F1 | Train | Descriptors/imatge | Segons | Δ vs millor (EE) | Veredicte | Etapa 2 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | step=8, size=8 | 0.647 ± 0.039 | 0.643 | 0.999 | 1944 | 83.4 | +0.0 (5.5) | millor | ✔ |
| 2 | step=12, size=16 | 0.613 ± 0.040 | 0.608 | 0.999 | 805 | 67.4 | -3.3 (5.6) | indistingible del millor | ✔ |
| 3 | step=12, size=8 | 0.600 ± 0.040 | 0.588 | 0.999 | 864 | 56.7 | -4.7 (5.6) | indistingible del millor | ✔ |
| 4 | step=16, size=8 | 0.587 ± 0.040 | 0.578 | 0.999 | 486 | 62.5 | -6.0 (5.6) | indistingible del millor | ✔ |
| 5 | step=16, size=16 | 0.567 ± 0.040 | 0.549 | 0.999 | 486 | 72.7 | -8.0 (5.6) | indistingible del millor | ✔ |
| 6 | step=8, size=16 | 0.560 ± 0.041 | 0.553 | 0.999 | 1855 | 75.5 | -8.7 (5.6) | indistingible del millor |  |
| 7 | step=12, size=24 | 0.533 ± 0.041 | 0.521 | 0.999 | 805 | 69.4 | -11.3 (5.6) | pitjor (supera el soroll) |  |
| 8 | step=16, size=24 | 0.520 ± 0.041 | 0.509 | 0.999 | 442 | 72.9 | -12.7 (5.6) | pitjor (supera el soroll) |  |
| 9 | step=8, size=32 | 0.507 ± 0.041 | 0.506 | 0.999 | 1683 | 68.2 | -14.0 (5.6) | pitjor (supera el soroll) |  |
| 10 | step=8, size=24 | 0.493 ± 0.041 | 0.480 | 0.999 | 1768 | 74.7 | -15.3 (5.6) | pitjor (supera el soroll) |  |
| 11 | step=12, size=32 | 0.493 ± 0.041 | 0.492 | 0.999 | 748 | 61.7 | -15.3 (5.6) | pitjor (supera el soroll) |  |
| 12 | step=16, size=32 | 0.473 ± 0.041 | 0.467 | 0.999 | 442 | 75.0 | -17.3 (5.6) | pitjor (supera el soroll) |  |

## Efecte de cada paràmetre (mitjana sobre l'altre)

- **step (px entre punts)**: 8 → 0.552, 12 → 0.560, 16 → 0.537 · rang 2.3 punts.
- **size (px del tros)**: 8 → 0.611, 16 → 0.580, 24 → 0.516, 32 → 0.491 · rang 12.0 punts.
- Un rang per sota de ~7.8 punts és comparable amb el soroll: el paràmetre gairebé no importa.
- Correlació entre quantitat de frames per pista i accuracy (Spearman): +0.33; entre frames i temps: +0.27.

Nota: size < step deixa forats entre els trossos descrits; size > step fa que es solapin. Un step més petit dona més descriptors per imatge (més cost de K-Means i d'histograma).

## Gràfiques

- `e1_01_heatmap.png`: accuracy de validation (± EE) de cada combinació.
- `e1_02_linies.png`: efecte de cada paràmetre amb l'altre fix.
- `e1_03_frames_temps.png`: accuracy i cost segons la quantitat de frames/descriptors.
- `e1_04_ranking.png`: rànquing amb el veredicte i les que passen a l'etapa 2.
