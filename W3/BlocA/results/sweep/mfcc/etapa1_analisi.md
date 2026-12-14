# Escombrat · etapa 1 · MFCC (20)

_Xifres calculades automàticament. La interpretació va al README (D8)._

- Què varia: **mida de finestra × solapament**; k fixa = **1000**; Random Forest (200 arbres).
- **Sense K-fold:** diccionari i classificador entrenats amb el train; accuracy mesurada a validation (150 pistes). Test no tocat.
- Configuracions provades: 12. **Millor:** fft=256, ov=25% → accuracy **0.720** (EE binomial ±0.037), macro F1 0.717.
- Soroll: amb 150 pistes, l'error estàndard és ≈ 3.7 punts. «Indistingible» vol dir |Δ| < 2·EE(Δ) (EE(Δ) = sqrt(EE_a² + EE_b²), orientatiu).
- Passen a l'etapa 2 les **5** primeres. Indistingibles del millor: 12 de 12.

| # | Configuració | Accuracy val (± EE) | Macro F1 | Train | Frames/pista | Segons | Δ vs millor (EE) | Veredicte | Etapa 2 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | fft=256, ov=25% | 0.720 ± 0.037 | 0.717 | 0.999 | 3446 | 23.5 | +0.0 (5.2) | millor | ✔ |
| 2 | fft=128, ov=75% | 0.720 ± 0.037 | 0.718 | 0.999 | 20672 | 50.9 | +0.0 (5.2) | indistingible del millor | ✔ |
| 3 | fft=512, ov=75% | 0.713 ± 0.037 | 0.709 | 0.999 | 5168 | 23.0 | -0.7 (5.2) | indistingible del millor | ✔ |
| 4 | fft=256, ov=50% | 0.713 ± 0.037 | 0.711 | 0.999 | 5168 | 21.5 | -0.7 (5.2) | indistingible del millor | ✔ |
| 5 | fft=1024, ov=25% | 0.707 ± 0.037 | 0.703 | 0.999 | 862 | 18.2 | -1.3 (5.2) | indistingible del millor | ✔ |
| 6 | fft=128, ov=25% | 0.700 ± 0.037 | 0.696 | 0.999 | 6891 | 40.8 | -2.0 (5.2) | indistingible del millor |  |
| 7 | fft=1024, ov=75% | 0.693 ± 0.038 | 0.690 | 0.999 | 2584 | 25.9 | -2.7 (5.3) | indistingible del millor |  |
| 8 | fft=128, ov=50% | 0.680 ± 0.038 | 0.673 | 0.999 | 10336 | 29.8 | -4.0 (5.3) | indistingible del millor |  |
| 9 | fft=512, ov=25% | 0.680 ± 0.038 | 0.674 | 0.999 | 1723 | 22.3 | -4.0 (5.3) | indistingible del millor |  |
| 10 | fft=1024, ov=50% | 0.680 ± 0.038 | 0.678 | 0.999 | 1292 | 18.5 | -4.0 (5.3) | indistingible del millor |  |
| 11 | fft=512, ov=50% | 0.660 ± 0.039 | 0.660 | 0.999 | 2584 | 21.1 | -6.0 (5.3) | indistingible del millor |  |
| 12 | fft=256, ov=75% | 0.653 ± 0.039 | 0.652 | 0.999 | 10336 | 36.9 | -6.7 (5.3) | indistingible del millor |  |

## Efecte de cada paràmetre (mitjana sobre l'altre)

- **n_fft (mida de finestra)**: 128 → 0.700, 256 → 0.696, 512 → 0.684, 1024 → 0.693 · rang 1.6 punts.
- **solapament**: 25% → 0.702, 50% → 0.683, 75% → 0.695 · rang 1.8 punts.
- Un rang per sota de ~7.3 punts és comparable amb el soroll: el paràmetre gairebé no importa.
- Correlació entre quantitat de frames per pista i accuracy (Spearman): +0.16; entre frames i temps: +0.86.

## Control de hop (mateix hop = mateix nombre de frames, finestra diferent)

| hop | Configuracions (accuracy) |
|---|---|
| 64 | fft=128, ov=50%: 0.680 · fft=256, ov=75%: 0.653 |
| 128 | fft=512, ov=75%: 0.713 · fft=256, ov=50%: 0.713 |
| 256 | fft=1024, ov=75%: 0.693 · fft=512, ov=50%: 0.660 |

Si finestres diferents amb el mateix hop rendeixen igual, el que importa és el nombre de frames, no la mida de finestra.

## Gràfiques

- `e1_01_heatmap.png`: accuracy de validation (± EE) de cada combinació.
- `e1_02_linies.png`: efecte de cada paràmetre amb l'altre fix.
- `e1_03_frames_temps.png`: accuracy i cost segons la quantitat de frames/descriptors.
- `e1_04_ranking.png`: rànquing amb el veredicte i les que passen a l'etapa 2.
